from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from .config import load_config
from .export import export_recap_montage
from .pipeline import run_pipeline
from .report import write_html_report
from .models import FootballEvent
from .recap60 import generate_60s_match_recap_from_full_match
from .branding import download_branding_assets
from .render_outputs import generate_recap60_with_branding
from .transition_cleaner import clean_video_remove_transition_overlays
from .debug_artifacts import DebugArtifacts, ffprobe_info, make_contact_sheet
from .utils.taxonomy import dump_secondary_tags_csv, load_primary_families, load_secondary_tags

logger = logging.getLogger(__name__)


ROOT = Path(__file__).resolve().parents[1]
STORAGE_ROOT = Path(os.environ.get("STORAGE_ROOT") or ROOT)
OUTPUTS = Path(os.environ.get("OUTPUTS_DIR") or (STORAGE_ROOT / "outputs"))
VIDEOS = Path(os.environ.get("VIDEOS_DIR") or (STORAGE_ROOT / "videos"))
LOCALHOST_RENDER_MODE = (os.environ.get("LOCALHOST_RENDER_QUALITY_MODE") or "preview").strip().lower()
LOCALHOST_DEFAULT_PROFILE = "balanced"
JOB_SPEED_MODE = (os.environ.get("LOCALHOST_JOB_MODE") or "full").strip().lower()
AUTO_PRESET_GROUPS = [
    token.strip().upper()
    for token in (os.environ.get("AUTO_PRESET_GROUPS") or "QS,GD,CL,CB").split(",")
    if token.strip()
]
LOCALHOST_MAX_RENDER_WORKERS = max(
    1,
    int(
        os.environ.get("LOCALHOST_MAX_RENDER_WORKERS")
        or "1"
    ),
)

RECOMMENDED_PRIMARY_FAMILIES = ",".join(
    [
        "goal",
        "penalty_scored",
        "penalty_saved",
        "penalty_missed",
        "missed_goal",
        "big_save",
        "red_card",
        "fighting_scene",
        "yellow_card",
    ]
)

RECOMMENDED_SECONDARY_TAGS = ",".join(
    [
        "winning_goal",
        "equalizer",
        "late_drama",
        "var_related",
        "controversial",
        "one_on_one",
        "top_corner",
        "long_shot",
        "emotional_celebration",
        "defensive_error",
    ]
)

RECAP_VARIANTS: list[dict[str, str]] = [
    {"key": "full_recap_60s", "mode": "full", "label": "Full Match Recap", "preset_field": "full_recap_preset", "filename": "full_recap_60s.mp4", "description": "Fast start-to-end match story across the whole timeline."},
    {"key": "goals_attempts_60s", "mode": "goals_attempts", "label": "Goals + Attempts Rapid Cut", "preset_field": "goals_attempts_preset", "filename": "goals_attempts_60s.mp4", "description": "Rapid shot → miss/save/goal → reaction montage."},
    {"key": "penalties_var_referee_60s", "mode": "penalties_var_referee", "label": "Penalty / VAR / Referee", "preset_field": "penalties_var_referee_preset", "filename": "penalties_var_referee_60s.mp4", "description": "Penalty, VAR, foul, card, corner, free kick, and referee drama."},
    {"key": "best_attacks_60s", "mode": "best_attacks", "label": "Best Attacks", "preset_field": "best_attacks_preset", "filename": "best_attacks_60s.mp4", "description": "Dangerous attacks, counters, crosses, dribbles, key passes, and big chances."},
    {"key": "drama_emotion_60s", "mode": "drama_emotion", "label": "Drama + Emotion", "preset_field": "drama_emotion_preset", "filename": "drama_emotion_60s.mp4", "description": "Fights, fouls, arguments, celebration, disappointment, crowd, coach, and player emotion."},
    {"key": "viral_moments_60s", "mode": "viral", "label": "Top Viral Moments", "preset_field": "viral_moments_preset", "filename": "viral_moments_60s.mp4", "description": "Most exciting and shareable moments from the whole match."},
]

FAST_LIVE_PRESET_GROUPS = ["QS", "GD"]
FAST_LIVE_VARIANT_KEYS = {
    "full_recap_60s",
    "goals_attempts_60s",
    "penalties_var_referee_60s",
    "drama_emotion_60s",
}


def _active_preset_groups() -> list[str]:
    if JOB_SPEED_MODE == "full":
        return list(AUTO_PRESET_GROUPS)
    env_groups = [
        token.strip().upper()
        for token in (os.environ.get("LOCALHOST_FAST_PRESET_GROUPS") or ",".join(FAST_LIVE_PRESET_GROUPS)).split(",")
        if token.strip()
    ]
    groups = [group for group in AUTO_PRESET_GROUPS if group in env_groups]
    return groups or list(FAST_LIVE_PRESET_GROUPS)


def _active_recap_variants() -> list[dict[str, str]]:
    if JOB_SPEED_MODE == "full":
        return list(RECAP_VARIANTS)
    return [variant for variant in RECAP_VARIANTS if variant["key"] in FAST_LIVE_VARIANT_KEYS]


def _format_duration_short(seconds: float | int | None) -> str:
    if seconds is None:
        return ""
    sec = int(max(0, round(float(seconds))))
    if sec < 60:
        return f"{sec}s"
    minutes, rem = divmod(sec, 60)
    if minutes < 60:
        return f"{minutes}m {rem:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _estimate_total_runtime_sec(job: dict[str, Any]) -> float:
    payload = job.get("payload") or {}
    profile = str(payload.get("profile") or "fast")
    base_by_profile = {
        "fast": 720.0,
        "balanced": 1080.0,
        "accurate": 1500.0,
    }
    base = float(base_by_profile.get(profile, 390.0))
    branding_penalty = float(len(_active_preset_groups())) * 45.0
    return max(900.0, base + branding_penalty)


def _estimate_remaining_sec(job: dict[str, Any]) -> float | None:
    status = str(job.get("status") or "")
    if status in {"done", "error"}:
        return 0.0
    created_at = float(job.get("created_at") or _now())
    elapsed = max(0.0, _now() - created_at)
    pct = float(job.get("progress_percent") or 0.0)
    predicted_total = _estimate_total_runtime_sec(job)
    if pct >= 5.0:
        pace_total = elapsed / max(0.05, pct / 100.0)
        predicted_total = max(predicted_total * 0.75, min(predicted_total * 1.6, pace_total))
    remaining = max(0.0, predicted_total - elapsed)
    return remaining


def _select_diverse_ranked_events(events: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    if top_n <= 0:
        return []
    priority_groups = [
        ["goal", "penalty_scored"],
        ["missed_goal", "big_save"],
        ["red_card", "fighting_scene", "yellow_card"],
        ["goal", "penalty_saved", "penalty_missed"],
    ]
    by_family: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        family = str(event.get("primary_family", "") or "other")
        by_family.setdefault(family, []).append(event)
    for family_events in by_family.values():
        family_events.sort(key=lambda e: int(e.get("rank", 999999)))

    selected: list[dict[str, Any]] = []
    used_ids: set[int] = set()

    def take_from_group(families: list[str]) -> None:
        best_candidate = None
        best_family = None
        for family in families:
            family_events = by_family.get(family) or []
            while family_events and id(family_events[0]) in used_ids:
                family_events.pop(0)
            if not family_events:
                continue
            candidate = family_events[0]
            if best_candidate is None or int(candidate.get("rank", 999999)) < int(best_candidate.get("rank", 999999)):
                best_candidate = candidate
                best_family = family
        if best_candidate is None:
            return
        used_ids.add(id(best_candidate))
        selected.append(best_candidate)
        if best_family and by_family.get(best_family):
            by_family[best_family] = [e for e in by_family[best_family] if id(e) != id(best_candidate)]

    for families in priority_groups:
        if len(selected) >= top_n:
            break
        take_from_group(families)

    remaining = sorted(events, key=lambda e: int(e.get("rank", 999999)))
    for event in remaining:
        if len(selected) >= top_n:
            break
        ident = id(event)
        if ident in used_ids:
            continue
        used_ids.add(ident)
        selected.append(event)

    return selected[:top_n]


def _find_overlap_event(events: list[dict[str, Any]], start: float, end: float) -> dict[str, Any] | None:
    best = None
    best_overlap = 0.0
    for event in events:
        if not isinstance(event, dict):
            continue
        a = float(event.get("start_sec", event.get("clip_start_sec", 0.0)) or 0.0)
        b = float(event.get("end_sec", event.get("clip_end_sec", a)) or a)
        overlap = max(0.0, min(end, b) - max(start, a))
        if overlap > best_overlap:
            best_overlap = overlap
            best = event
    return best


def _build_transcript_rows(analysis_data: dict[str, Any]) -> list[dict[str, str]]:
    events = [e for e in (analysis_data.get("events") or []) if isinstance(e, dict)]
    transcript_segments = [s for s in (analysis_data.get("transcript_segments") or []) if isinstance(s, dict)]
    rows: list[dict[str, str]] = []

    def fmt_t(t: float) -> str:
        total = int(max(0, round(float(t))))
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    if transcript_segments:
        for seg in transcript_segments:
            start = float(seg.get("start", 0.0) or 0.0)
            end = float(seg.get("end", start) or start)
            text = str(seg.get("text", "") or "").strip()
            if not text:
                continue
            ev = _find_overlap_event(events, start, end)
            event_type = str((ev or {}).get("primary_family", "") or "commentary")
            if ev:
                suggested = {
                    "goal": "Use for goal kick + net + celebration beats",
                    "missed_goal": "Use for shot + miss/save/post + reaction",
                    "big_save": "Use for save + rebound tension",
                    "penalty_scored": "Use for penalty kick + goal reaction",
                    "penalty_missed": "Use for penalty miss + emotion",
                    "penalty_saved": "Use for penalty save + crowd reaction",
                    "red_card": "Use for referee decision / protest sequence",
                    "yellow_card": "Use for foul / warning / argument sequence",
                    "fighting_scene": "Use for drama / confrontation beat",
                }.get(event_type, "Use as commentary bridge or reaction beat")
            else:
                suggested = "Use as commentary bridge or atmosphere"
            rows.append(
                {
                    "start": fmt_t(start),
                    "end": fmt_t(end),
                    "speaker": "Commentator/Audio",
                    "text": text,
                    "event_type": event_type,
                    "suggested_usage": suggested,
                }
            )
        return rows

    for event in sorted(events, key=lambda e: float(e.get("peak_time", e.get("start_sec", 0.0)) or 0.0)):
        start = float(event.get("start_sec", event.get("clip_start_sec", 0.0)) or 0.0)
        end = float(event.get("end_sec", event.get("clip_end_sec", start)) or start)
        family = str(event.get("primary_family", "") or "event")
        reason = ", ".join((event.get("matched_keywords") or [])[:3]) or family.replace("_", " ")
        rows.append(
            {
                "start": fmt_t(start),
                "end": fmt_t(end),
                "speaker": "Detected event",
                "text": f"{family.replace('_', ' ').title()} moment. Keywords/signals: {reason}.",
                "event_type": family,
                "suggested_usage": "Use as timestamped event script fallback",
            }
        )
    return rows


def _runtime_debug() -> dict[str, Any]:
    """
    Helps detect stale imports / wrong working directory issues.
    If you see config schema errors, this tells you which file Python is actually importing.
    """
    try:
        import src  # type: ignore

        src_file = getattr(src, "__file__", None)
    except Exception:
        src_file = None
    try:
        from . import config as cfg_mod

        cfg_file = getattr(cfg_mod, "__file__", None)
        ocr_fields = list(getattr(getattr(cfg_mod, "OCRConfig", object), "__dataclass_fields__", {}).keys())
    except Exception:
        cfg_file = None
        ocr_fields = []
    return {"cwd": os.getcwd(), "src_file": src_file, "config_file": cfg_file, "ocr_fields": ocr_fields}


def _build_output_groups(
    *,
    job_id: str,
    out_dir: Path,
    rendered_outputs: dict[str, Path],
    has_mode_events_fn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output_groups: list[dict[str, Any]] = []
    output_rows: list[dict[str, Any]] = []
    active_presets = _active_preset_groups()
    active_variants = _active_recap_variants()
    for preset_name in active_presets:
        rows = []
        for idx, variant in enumerate(active_variants, start=1):
            out_file = out_dir / preset_name / variant["filename"]
            exists = out_file.exists() or f"{preset_name}_{variant['key']}" in rendered_outputs
            duration_text = ""
            notes = ""
            status = "Pending"
            url = ""
            if exists and out_file.exists():
                try:
                    duration_text = _format_duration_short(float(ffprobe_info(out_file).get("format", {}).get("duration") or 0.0))
                except Exception:
                    duration_text = ""
                status = "Ready"
                url = f"/files/{job_id}/{preset_name}/{variant['filename']}"
            elif variant["mode"] == "penalties_var_referee" and not has_mode_events_fn("penalties_var_referee"):
                status = "Fallback"
                notes = "No direct penalty found; fallback should favor set-piece / referee moments."
            else:
                status = "Queued"
            row = {
                "output_no": str(idx),
                "category": variant["label"],
                "duration": duration_text or "—",
                "description": variant["description"],
                "url": url,
                "status": status,
                "notes": notes,
            }
            rows.append(row)
            output_rows.append({"preset": preset_name, **row})
        output_groups.append({"preset": preset_name, "rows": rows})
    return output_groups, output_rows


def _render_variant_task(
    *,
    cleaned_video: Path,
    analysis_path: Path,
    out_path: Path,
    cfg: Any,
    branding: Any,
    branding_preset: str,
    recap_mode: str,
    target_total_sec: float,
    max_transitions: int,
    render_mode: str,
) -> Path:
    try:
        generate_recap60_with_branding(
            video_path=cleaned_video,
            analysis_json_path=analysis_path,
            out_path=out_path,
            cfg=cfg,
            branding=branding,
            branding_preset=branding_preset,
            debug=None if render_mode == "preview" else None,
            recap_mode=recap_mode,
            target_total_sec=target_total_sec,
            max_transitions=max_transitions,
            dry_run=False,
        )
    except Exception:
        generate_recap60_with_branding(
            video_path=cleaned_video,
            analysis_json_path=analysis_path,
            out_path=out_path,
            cfg=cfg,
            branding=None,
            branding_preset="none",
            debug=None,
            recap_mode=recap_mode,
            target_total_sec=target_total_sec,
            max_transitions=max_transitions,
            dry_run=False,
        )
    return out_path


def _now() -> float:
    return time.time()


def _extract_gdrive_id(url: str) -> str | None:
    url = (url or "").strip()
    m = re.search(r"/file/d/([^/]+)/", url)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([^&]+)", url)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{20,}", url):
        return url
    return None


class JobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create(self, payload: dict[str, Any]) -> str:
        job_id = uuid.uuid4().hex[:12]
        now = _now()
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "created_at": now,
                "updated_at": now,
                "stage_started_at": now,
                "payload": payload,
                "out_dir": str(OUTPUTS / job_id),
                "message": "",
                "progress_percent": 0,
                "current_stage": "Queued",
                "outputs_ready": False,
                "outputs": {},
                "error": None,
            }
        return job_id

    def update(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            j = self._jobs.get(job_id)
            if not j:
                return
            old_stage = str(j.get("current_stage") or "")
            j.update(kwargs)
            now = _now()
            j["updated_at"] = now
            new_stage = str(j.get("current_stage") or "")
            if "current_stage" in kwargs and new_stage != old_stage:
                j["stage_started_at"] = now

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None


JOBS = JobStore()


app = FastAPI(title="Football Highlight Detector")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    active_presets = _active_preset_groups()
    active_variants = _active_recap_variants()
    mode_label = "Full production mode" if JOB_SPEED_MODE == "full" else "Fast live mode"
    html = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Football Highlight Detector</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 0; background: #f5f7fb; color: #18212f; }}
    .page {{ max-width: 980px; margin: 0 auto; padding: 36px 20px 56px; }}
    h1 {{ margin: 0 0 8px; font-size: 42px; line-height: 1.05; }}
    .sub {{ color: #556070; font-size: 16px; margin-bottom: 26px; max-width: 760px; }}
    input {{ padding: 14px 16px; width: 100%; border: 1px solid #ced6e0; border-radius: 14px; font-size: 16px; box-sizing: border-box; }}
    button {{ padding: 14px 20px; border: 0; border-radius: 14px; background: #0b65c2; color: white; font-weight: 700; font-size: 16px; cursor: pointer; }}
    .row {{ margin: 14px 0; }}
    .card {{ background: white; border: 1px solid #e4e8ef; border-radius: 18px; padding: 24px; box-shadow: 0 8px 24px rgba(17,24,39,.05); }}
    .pill {{ display:inline-block; padding:8px 12px; border-radius:999px; background:#eef4ff; color:#0b65c2; font-weight:600; margin:6px 8px 0 0; }}
    .muted {{ color:#627084; font-size:14px; }}
  </style>
</head>
<body>
  <div class="page">
    <h1>Football Highlight Detector</h1>
    <div class="sub">Paste one full-match video link and the system will automatically generate all branded football recap outputs with balanced analysis and all football families/tags enabled. Results appear one by one as each video finishes.</div>
    <div class="card">
      <form method="post" action="/run">
        <div class="row">
          <label>Original match video link</label><br/>
          <input name="gdrive_url" placeholder="https://drive.google.com/file/d/FILE_ID/view?... or FILE_ID" required />
        </div>
        <div class="row muted">
          Auto settings:
          <span class="pill">Profile: balanced</span>
          <span class="pill">Primary families: all</span>
          <span class="pill">Secondary tags: all</span>
          <span class="pill">{mode_label}</span>
          <span class="pill">Preset sets: {", ".join(active_presets)}</span>
          <span class="pill">Categories: {len(active_variants)}</span>
          <span class="pill">Render mode: {LOCALHOST_RENDER_MODE}</span>
        </div>
        <div class="row">
          <button type="submit">Generate All Outputs</button>
        </div>
      </form>
      <div class="row muted">Output folder: {OUTPUTS}</div>
    </div>
  </div>
</body>
</html>
"""
    return html


@app.post("/run")
def run(
    gdrive_url: str = Form(...),
    profile: str = Form("balanced"),
    primary_taxonomy_path: str = Form("taxonomy/primary_families.csv"),
    primary_families: str = Form(""),
    secondary_taxonomy_path: str = Form("taxonomy/secondary_tags.csv"),
    categories: str = Form(""),
) -> RedirectResponse:
    file_id = _extract_gdrive_id(gdrive_url)
    if not file_id:
        raise HTTPException(status_code=400, detail="Could not parse Google Drive file id from URL.")
    job_id = JOBS.create(
        {
            "file_id": file_id,
            "profile": profile,
            "primary_taxonomy_path": primary_taxonomy_path,
            "primary_families": primary_families,
            "secondary_taxonomy_path": secondary_taxonomy_path,
            "categories": categories,
        }
    )

    t = threading.Thread(target=_run_job, args=(job_id,), daemon=True)
    t.start()
    return RedirectResponse(url=f"/job/{job_id}", status_code=303)


@app.get("/job/{job_id}", response_class=HTMLResponse)
def job_page(job_id: str) -> str:
    html = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Job {job_id}</title>
  <style>
    :root {{
      --bg: #f5f7fb;
      --card: #ffffff;
      --line: #e4e8ef;
      --text: #18212f;
      --muted: #6b7787;
      --blue: #0b65c2;
      --blue-soft: #eef4ff;
      --green: #0f8a4b;
      --green-soft: #eaf8f0;
      --amber: #a56100;
      --amber-soft: #fff4de;
      --gray-soft: #f3f5f8;
    }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 0; background: var(--bg); color: var(--text); }}
    .page {{ max-width: 1280px; margin: 0 auto; padding: 28px 20px 56px; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', 'Courier New', monospace; }}
    a {{ color: var(--blue); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .hero {{ background: var(--card); border: 1px solid var(--line); border-radius: 20px; padding: 24px; box-shadow: 0 10px 28px rgba(17,24,39,.05); }}
    .progress-shell {{ border: 1px solid var(--line); border-radius: 999px; padding: 6px; margin: 14px 0 10px; background: #fbfcfe; }}
    .progress-bar {{ height: 16px; width: 0%; background: linear-gradient(90deg, #0b65c2, #2793ff); border-radius: 999px; transition: width .35s ease; }}
    .result-card {{ overflow:auto; background:var(--card); border:1px solid var(--line); border-radius:18px; box-shadow:0 8px 24px rgba(17,24,39,.05); }}
    table {{ border-collapse:collapse; width:100%; }}
    th {{ background:#f7f9fc; color:#314054; font-size:14px; }}
    th, td {{ padding:12px 10px; border-top:1px solid #e9edf3; vertical-align: top; }}
    tr:first-child th {{ border-top:0; }}
    .status-pill {{ display:inline-block; padding:6px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
    .status-ready {{ background:var(--green-soft); color:var(--green); }}
    .status-queued, .status-pending {{ background:var(--gray-soft); color:var(--muted); }}
    .status-fallback {{ background:var(--amber-soft); color:var(--amber); }}
    .preview-card {{ display:flex; flex-direction:column; gap:8px; min-width:220px; }}
    .preview-card video {{ width:220px; max-width:100%; border-radius:14px; background:#000; box-shadow:0 4px 12px rgba(0,0,0,.12); }}
    .download-table {{ margin-top: 22px; }}
    .section-title {{ margin: 24px 0 12px; }}
    .muted {{ color: var(--muted); }}
  </style>
</head>
<body>
  <div class="page">
  <h1>Job {job_id}</h1>
  <div class="hero mono" style="max-width: 960px;">
    <div id="stage">Loading...</div>
    <div class="progress-shell">
      <div id="bar" class="progress-bar"></div>
    </div>
    <div style="display:flex; gap:18px; align-items:center; flex-wrap:wrap;">
      <div id="pct">0%</div>
    </div>
  </div>
  <div id="links"></div>
  <script>
    function statusClass(status) {{
      const s = String(status || '').toLowerCase();
      if (s === 'ready') return 'status-pill status-ready';
      if (s === 'fallback') return 'status-pill status-fallback';
      return 'status-pill status-queued';
    }}
    async function poll() {{
      const r = await fetch("/status/{job_id}");
      const j = await r.json();
      document.getElementById("stage").textContent = (j.current_stage || "") + (j.message ? (" — " + j.message) : "");
      document.getElementById("pct").textContent = String(j.progress_percent || 0) + "%";
      document.getElementById("bar").style.width = String(j.progress_percent || 0) + "%";
      const links = document.getElementById("links");
      links.innerHTML = "";
      const o = j.outputs || {{}};
      const outputGroups = j.output_groups || [];
      if (outputGroups.length) {{
        const zip = o.zip || "";
        let html = "";
            html += '<h3 class=\"section-title\">Generated results</h3>';
            for (const group of outputGroups) {{
              html += '<h4 style=\"margin:22px 0 10px;\">Preset Set: ' + (group.preset || '') + '</h4>';
              html += '<div class=\"result-card\">';
              html += '<table cellpadding=\"0\" cellspacing=\"0\" style=\"min-width:980px;\">';
              html += '<tr><th align=\"left\">Output No</th><th align=\"left\">Category</th><th align=\"left\">Duration</th><th align=\"left\">Description</th><th align=\"left\">Video Preview/Download</th><th align=\"left\">Status</th><th align=\"left\">Notes</th></tr>';
              for (const row of (group.rows || [])) {{
                html += '<tr>' +
                  '<td>' + (row.output_no || '') + '</td>' +
                  '<td><strong>' + (row.category || '') + '</strong></td>' +
                  '<td>' + (row.duration || '') + '</td>' +
                  '<td><span class=\"muted\">' + (row.description || '') + '</span></td>' +
                  '<td>' + (row.url
                    ? (
                        '<div class=\"preview-card\">' +
                        '<video src=\"' + row.url + '\" controls preload=\"metadata\" playsinline></video>' +
                        '<a href=\"' + row.url + '\" target=\"_blank\">Preview / Download</a>' +
                      '</div>'
                    )
                    : '<span style=\"color:#768397;\">Waiting…</span>') + '</td>' +
                  '<td><span class=\"' + statusClass(row.status) + '\">' + (row.status || '') + '</span></td>' +
                  '<td><span class=\"muted\">' + (row.notes || '') + '</span></td>' +
                '</tr>';
              }}
              html += '</table></div>';
            }}
            if (j.outputs_ready) {{
              html += '<p style=\"margin-top:14px;\"><a href=\"/files/{job_id}/report.html\" target=\"_blank\">Open report.html</a> · <a href=\"/files/{job_id}/events.csv\" target=\"_blank\">events.csv</a> · <a href=\"/files/{job_id}/analysis.json\" target=\"_blank\">analysis.json</a> · <a href=\"' + (o.script_txt || '#') + '\" target=\"_blank\">Full script (.txt)</a></p>';
              html += '<h3 class=\"section-title\">Downloads</h3>';
              html += '<div class=\"result-card download-table\">';
              html += '<table cellpadding=\"0\" cellspacing=\"0\" style=\"min-width:760px;\">';
              html += '<tr><th align=\"left\">Resource</th><th align=\"left\">Link</th></tr>';
              html += '<tr><td>Open report.html</td><td><a href=\"/files/{job_id}/report.html\" target=\"_blank\">Open report.html</a></td></tr>';
              html += '<tr><td>events.csv</td><td><a href=\"/files/{job_id}/events.csv\" target=\"_blank\">events.csv</a></td></tr>';
              html += '<tr><td>analysis.json</td><td><a href=\"/files/{job_id}/analysis.json\" target=\"_blank\">analysis.json</a></td></tr>';
              html += '<tr><td>Full script (.txt)</td><td><a href=\"' + (o.script_txt || '#') + '\" target=\"_blank\">Full script (.txt)</a></td></tr>';
              if (zip) html += '<tr><td>All outputs (.zip)</td><td><a href=\"' + zip + '\" target=\"_blank\">Download all outputs (.zip)</a></td></tr>';
              html += '</table></div>';
            }}
            links.innerHTML = html;
      }}
      if (j.status === "error") {{
        links.innerHTML = `<p><a href="/">Back</a></p>`;
      }}
      if (j.status !== "done" && j.status !== "error") {{
        setTimeout(poll, 2000);
      }}
    }}
    poll();
  </script>
</div>
</body>
</html>
"""
    return html


@app.get("/status/{job_id}")
def status(job_id: str) -> JSONResponse:
    j = JOBS.get(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found.")
    created_at = float(j.get("created_at") or _now())
    elapsed_sec = max(0.0, _now() - created_at)
    remaining_sec = _estimate_remaining_sec(j)
    # Public-ish shape for frontend polling.
    out = {
        "job_id": j.get("job_id"),
        "status": j.get("status"),
        "progress_percent": int(j.get("progress_percent") or 0),
        "current_stage": j.get("current_stage") or "",
        "message": j.get("message") or "",
        "elapsed_sec": elapsed_sec,
        "elapsed_text": _format_duration_short(elapsed_sec),
        "estimated_remaining_sec": remaining_sec,
        "eta_text": "done" if str(j.get("status") or "") == "done" else (_format_duration_short(remaining_sec) if remaining_sec is not None else "calculating..."),
        "outputs_ready": bool(j.get("outputs_ready") or False),
        "outputs": j.get("outputs") or {},
        "outputs_summary": j.get("outputs_summary") or {},
        "output_groups": j.get("output_groups") or [],
        "output_rows": j.get("output_rows") or [],
        "transcript_rows": j.get("transcript_rows") or [],
        "error": j.get("error"),
    }
    return JSONResponse(out)


@app.get("/files/{job_id}/{path:path}")
def files(job_id: str, path: str) -> FileResponse:
    base = OUTPUTS / job_id
    p = (base / path).resolve()
    if not str(p).startswith(str(base.resolve())):
        raise HTTPException(status_code=400, detail="Invalid path.")
    if not p.exists():
        # If report is missing (e.g., after an upgrade), regenerate it from analysis.json.
        if path == "report.html":
            try:
                analysis_p = base / "analysis.json"
                if analysis_p.exists():
                    data = json.loads(analysis_p.read_text(encoding="utf-8"))
                    evs = [FootballEvent(**e) for e in (data.get("events") or []) if isinstance(e, dict)]
                    write_html_report(base, events=evs, summary={"ocr_summary": data.get("ocr_summary") or {}})
                    p = (base / path).resolve()
            except Exception:
                pass
        if not p.exists():
            raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(p)


@app.get("/clips/{job_id}", response_class=HTMLResponse)
def clips_index(job_id: str) -> str:
    clips_dir = OUTPUTS / job_id / "clips_30s"
    if not clips_dir.exists():
        return "<h3>No clips directory yet</h3>"
    links = []
    for p in sorted(clips_dir.glob("*.mp4")):
        rel = p.name
        links.append(f'<li><a href="/files/{job_id}/clips_30s/{rel}">{rel}</a></li>')
    return "<h2>30s highlight clips</h2><ul>" + "".join(links) + "</ul>"


@app.get("/zip/{job_id}")
def download_zip(job_id: str) -> FileResponse:
    import zipfile

    base = OUTPUTS / job_id
    if not base.exists():
        raise HTTPException(status_code=404, detail="Job not found.")
    zip_path = base / f"{job_id}_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(base.rglob("*")):
            if p.is_dir():
                continue
            if p.name.endswith(".zip"):
                continue
            zf.write(p, arcname=str(p.relative_to(base)))
    return FileResponse(zip_path)


@app.post("/montage/{job_id}")
def montage(job_id: str, category_id: str = Form(...)) -> RedirectResponse:
    base = OUTPUTS / job_id
    analysis = base / "analysis.json"
    if not analysis.exists():
        raise HTTPException(status_code=400, detail="analysis.json not found yet.")
    out_path = base / f"montage_{category_id}.mp4"
    export_recap_montage(analysis, out_path=out_path, category_id=category_id, dry_run=False)
    return RedirectResponse(url=f"/files/{job_id}/{out_path.name}", status_code=303)


@app.post("/recap60/{job_id}")
def recap60(job_id: str) -> RedirectResponse:
    base = OUTPUTS / job_id
    analysis = base / "analysis.json"
    if not analysis.exists():
        raise HTTPException(status_code=400, detail="analysis.json not found yet.")
    data = json.loads(analysis.read_text(encoding="utf-8"))
    video_path = Path(str(data.get("video_path", "")))
    if not video_path.exists():
        raise HTTPException(status_code=400, detail=f"video_path not found: {video_path}")
    out_path = base / "recap60.mp4"
    cfg = load_config(ROOT / "configs" / "default.yaml")
    generate_60s_match_recap_from_full_match(
        video_path=video_path,
        analysis_json_path=analysis,
        out_path=out_path,
        cfg=cfg,
        target_total_sec=60.0,
        dry_run=False,
    )
    return RedirectResponse(url=f"/files/{job_id}/{out_path.name}", status_code=303)


def _download_gdrive(file_id: str, out_path: Path) -> None:
    import subprocess
    import sys

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use gdown module (installed via requirements.txt)
    cmd = [sys.executable, "-m", "gdown", file_id, "-O", str(out_path)]
    subprocess.check_call(cmd)


def _run_job(job_id: str) -> None:
    j = JOBS.get(job_id)
    if not j:
        return
    payload = j["payload"]
    out_dir = Path(j["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "debug"
    debug = DebugArtifacts(out_dir=debug_dir)

    def stage(status: str, pct: int, current_stage: str, message: str) -> None:
        JOBS.update(job_id, status=status, progress_percent=int(pct), current_stage=str(current_stage), message=str(message))

    try:
        os.environ.setdefault("RENDER_QUALITY_MODE", LOCALHOST_RENDER_MODE)
        stage("queued", 1, "Queued", "Starting...")
        stage("downloading", 5, "Downloading original video", "Downloading from Google Drive...")
        file_id = str(payload["file_id"])
        video_path = VIDEOS / f"{job_id}.mp4"
        _download_gdrive(file_id, video_path)

        stage("validating", 10, "Validating source", "Checking downloaded file...")
        if not video_path.exists() or video_path.stat().st_size < 1024 * 1024:
            raise RuntimeError(f"Downloaded video is missing or too small: {video_path}")

        stage("cleaning", 12, "Cleaning source", "Removing broadcast transitions/graphic overlays from full video...")
        cleaned_dir = out_dir / "clean"
        cleaned_video, cleaned_intervals = clean_video_remove_transition_overlays(
            video_path,
            out_dir=cleaned_dir,
            sample_fps=2.0 if LOCALHOST_RENDER_MODE == "preview" else 3.0,
            merge_gap_sec=1.0,
            pad_sec=0.4,
        )
        if LOCALHOST_RENDER_MODE == "preview" and cleaned_video == video_path and cleaned_intervals:
            stage("cleaning", 14, "Cleaning source", "Fast preview mode: skipped expensive cleaned-video rebuild, using interval-aware trimming during render.")
        # Persist a record so all pipelines can prove they used the cleaned source.
        debug.quality_report["raw_video_path"] = str(video_path)
        debug.quality_report["cleaned_video_path"] = str(cleaned_video)
        try:
            debug.quality_report["raw_video_duration_sec"] = float(ffprobe_info(video_path).get("format", {}).get("duration") or 0.0)
        except Exception:
            pass
        try:
            debug.quality_report["cleaned_video_duration_sec"] = float(ffprobe_info(cleaned_video).get("format", {}).get("duration") or 0.0)
        except Exception:
            pass
        debug.quality_report["cleaned_intervals_count"] = int(len(cleaned_intervals))
        for it in cleaned_intervals:
            debug.transition_intervals.append({**it, "applied_to": "cleaner"})
        if cleaned_video != video_path:
            stage("cleaning", 14, "Cleaning source", f"Cleaned video created: {cleaned_video.name}")
        else:
            stage("cleaning", 14, "Cleaning source", "No overlays detected; using original video as cleaned source.")

        primary_path = (ROOT / str(payload["primary_taxonomy_path"])).resolve()
        secondary_path = (ROOT / str(payload["secondary_taxonomy_path"])).resolve()
        primary_rules = load_primary_families(primary_path)
        fams = [c.strip() for c in str(payload.get("primary_families", "")).split(",") if c.strip()]
        if fams:
            keep = set(fams)
            primary_rules = [r for r in primary_rules if r.category_id in keep]
        # Write filtered primary rules for reproducibility/debugging.
        # (We keep CSV writer minimal by reusing the old dump helper names.)
        from .utils.taxonomy import dump_primary_families_csv

        primary_csv = out_dir / "primary_selected.csv"
        dump_primary_families_csv(primary_csv, primary_rules)

        rules = load_secondary_tags(secondary_path)
        cats = [c.strip() for c in str(payload.get("categories", "")).split(",") if c.strip()]
        if cats:
            rules = [r for r in rules if r.category_id in set(cats)]
        profile = str(payload.get("profile", "fast"))
        if profile == "fast":
            from dataclasses import replace
            rules = [replace(r, threshold=min(float(r.threshold), 70.0)) for r in rules]
        secondary_csv = out_dir / "secondary_selected.csv"
        dump_secondary_tags_csv(secondary_csv, rules)

        cfg = load_config(ROOT / "configs" / "default.yaml")
        # Apply profile using CLI semantics: easiest is to pass in the same YAML and let it run,
        # but we reproduce the choice by calling the CLI profile overrides indirectly via flags in config.
        # Here we just run the pipeline and rely on taxonomy+config; profile is handled by window size toggles below.
        profile = profile
        from dataclasses import replace

        from .config import (
            ClassificationConfig,
            EventPeakDetectionConfig,
            EventnessWeights,
            OCRConfig,
            ScoringConfig,
            ScoringWeights,
            TranscriptionConfig,
        )

        if profile == "fast":
            cfg = cfg.__class__(**{**cfg.__dict__, "window_sec": 6.0})
            cfg = cfg.__class__(
                **{
                    **cfg.__dict__,
                    "transcription": TranscriptionConfig(**{**cfg.transcription.__dict__, "enabled": False}),
                    "ocr": replace(cfg.ocr, sample_every_sec=12.0, score_change_lookback_sec=180.0),
                    # Fast mode has weaker evidence (no transcript), so lower thresholds to avoid exporting nothing.
                    "classification": ClassificationConfig(**{**cfg.classification.__dict__, "candidate_threshold": 40.0, "export_threshold": 45.0}),
                    "event_detection": EventPeakDetectionConfig(
                        **{
                            **cfg.event_detection.__dict__,
                            "resolution_sec": 1.0,
                            "weights": EventnessWeights(**{**cfg.event_detection.weights.__dict__, "transcript_hit": 0.0}),
                        }
                    ),
                    "scoring": ScoringConfig(
                        weights=ScoringWeights(
                            transcript_hit=cfg.scoring.weights.transcript_hit,
                            negative_hit=cfg.scoring.weights.negative_hit,
                            audio_cue=24.0,
                            audio_z_per_unit=7.0,
                            visual_cue=12.0,
                            scoreboard_change_bonus=30.0,
                            replay_bonus=15.0,
                            late_minute_bonus=12.0,
                        )
                    ),
                }
            )
        elif profile == "balanced":
            cfg = cfg.__class__(**{**cfg.__dict__, "window_sec": 4.0})
            cfg = cfg.__class__(**{**cfg.__dict__, "ocr": replace(cfg.ocr, sample_every_sec=10.0)})
            cfg = cfg.__class__(**{**cfg.__dict__, "event_detection": EventPeakDetectionConfig(**{**cfg.event_detection.__dict__, "resolution_sec": 0.75})})

        cache_dir = out_dir / "branding_cache"
        stage("branding", 15, "Loading branding assets", "Downloading/caching branding assets (best-effort)...")
        def norm(p: str) -> str:
            return (p or "none").strip().lower()

        active_presets = _active_preset_groups()
        active_variants = _active_recap_variants()

        group_assets: dict[str, dict[str, Any]] = {}
        for preset_name in active_presets:
            group_assets[preset_name] = {
                "preset": norm(preset_name),
                "branding": download_branding_assets(
                    opening_preset=norm(preset_name),
                    transition_preset=norm(preset_name),
                    closing_preset=norm(preset_name),
                    kind="recap60",
                    cache_dir=cache_dir / preset_name.lower(),
                ),
            }

        stage("analyzing", 22, "Analyzing match", "Running analysis pipeline...")
        artifacts = run_pipeline(
            video_path=cleaned_video,
            primary_taxonomy=primary_csv,
            secondary_taxonomy=secondary_csv,
            cfg=cfg,
            out_dir=out_dir,
            dry_run=False,
            top_n=5,
        )
        stage("detecting", 45, "Detecting events", "Preparing outputs from analysis...")

        analysis_path = Path(artifacts.analysis_json)
        # Persist cleaner intervals in analysis.json so all downstream renderers can rely on them
        # (and avoid re-detecting short-scene clusters that would shrink duration).
        try:
            analysis_blob = json.loads(analysis_path.read_text(encoding="utf-8"))
            analysis_blob["raw_video_path"] = str(video_path)
            analysis_blob["cleaned_video_path"] = str(cleaned_video)
            analysis_blob["cleaner_removed_intervals"] = list(cleaned_intervals)
            analysis_path.write_text(json.dumps(analysis_blob, indent=2), encoding="utf-8")
        except Exception:
            pass
        # Pre-clean stage is now handled by the full-video cleaner.
        # We keep this stage for UI progress, but do not run scene-cut based transition detection here,
        # because it causes false positives and can shrink outputs when applied after cleaning.
        stage("detecting", 47, "Detecting events", "Pre-clean: using cleaner intervals from full-video cleaning stage...")

        analysis_data = json.loads(analysis_path.read_text(encoding="utf-8"))
        events_data = analysis_data.get("events") or []

        def _has_mode_events(mode: str) -> bool:
            if mode == "full":
                return True
            for e in events_data:
                if not isinstance(e, dict):
                    continue
                if not bool(e.get("exportable", True)) or str(e.get("status", "accepted")) not in {"accepted", "uncertain"}:
                    continue
                fam = str(e.get("primary_family", "") or "")
                tw = ((e.get("debug") or {}).get("transcript_windows") or {}) if isinstance(e.get("debug"), dict) else {}
                txt = " ".join(str(tw.get(k, "") or "") for k in ("around", "pre", "post", "full")).lower()
                if mode == "goals_attempts" and (fam in {"goal", "missed_goal", "big_save", "penalty_scored", "penalty_missed", "penalty_saved"} or any(k in txt for k in ["shot", "save", "header", "post", "crossbar", "miss", "attempt"])):
                    return True
                if mode == "penalties_var_referee" and (fam in {"penalty_scored", "penalty_missed", "penalty_saved", "penalty_awarded", "red_card", "yellow_card", "fighting_scene"} or any(k in txt for k in ["penalty", "var", "referee", "foul", "corner", "free kick", "set piece", "card", "protest"])):
                    return True
                if mode == "best_attacks" and (fam in {"goal", "missed_goal", "big_save", "penalty_scored", "penalty_missed", "penalty_saved"} or any(k in txt for k in ["attack", "counter", "cross", "dribble", "through", "chance", "box", "header", "shot"])):
                    return True
                if mode == "drama_emotion" and (fam in {"missed_goal", "big_save", "red_card", "yellow_card", "fighting_scene", "goal", "penalty_scored"} or any(k in txt for k in ["fight", "foul", "argue", "protest", "celebr", "disappoint", "crowd", "coach", "boo"])):
                    return True
                if mode == "viral":
                    return True
            return False

        initial_output_groups, initial_output_rows = _build_output_groups(
            job_id=job_id,
            out_dir=out_dir,
            rendered_outputs={},
            has_mode_events_fn=_has_mode_events,
        )
        JOBS.update(
            job_id,
            output_groups=initial_output_groups,
            output_rows=initial_output_rows,
            outputs_ready=False,
        )

        rendered_outputs: dict[str, Path] = {}
        render_jobs: list[dict[str, Any]] = []
        for preset_name in active_presets:
            preset_dir = out_dir / preset_name
            preset_dir.mkdir(parents=True, exist_ok=True)
            for variant in active_variants:
                render_jobs.append(
                    {
                        "preset_name": preset_name,
                        "variant": variant,
                        "out_path": preset_dir / variant["filename"],
                        "branding_bundle": group_assets[preset_name],
                    }
                )

        variant_start_pct = 55
        variant_span = 35
        total_jobs = len(render_jobs)
        max_workers = min(max(1, LOCALHOST_MAX_RENDER_WORKERS), max(1, total_jobs))
        stage(
            "rendering",
            variant_start_pct,
            "Generating 60s recap sets",
            f"Rendering {total_jobs} videos with {max_workers} worker{'s' if max_workers != 1 else ''}...",
        )
        completed_jobs = 0
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="recap-render") as pool:
            future_map = {
                pool.submit(
                    _render_variant_task,
                    cleaned_video=cleaned_video,
                    analysis_path=analysis_path,
                    out_path=job_spec["out_path"],
                    cfg=cfg,
                    branding=job_spec["branding_bundle"]["branding"],
                    branding_preset=str(job_spec["branding_bundle"]["preset"]),
                    recap_mode=str(job_spec["variant"]["mode"]),
                    target_total_sec=60.0,
                    max_transitions=3,
                    render_mode=LOCALHOST_RENDER_MODE,
                ): job_spec
                for job_spec in render_jobs
            }
            for future in as_completed(future_map):
                job_spec = future_map[future]
                preset_name = str(job_spec["preset_name"])
                variant = job_spec["variant"]
                out_p = Path(job_spec["out_path"])
                try:
                    result_path = future.result()
                    rendered_outputs[f"{preset_name}_{variant['key']}"] = Path(result_path)
                except Exception as e:
                    logger.exception("Render failed for %s · %s", preset_name, variant["label"])
                    raise RuntimeError(f"Render failed for {preset_name} · {variant['label']}: {e}") from e
                completed_jobs += 1
                pct = variant_start_pct + int(variant_span * (completed_jobs / max(1, total_jobs)))
                stage(
                    "rendering",
                    pct,
                    "Generating 60s recap sets",
                    f"Rendered {completed_jobs}/{total_jobs}: {preset_name} · {variant['label']}",
                )
                live_output_groups, live_output_rows = _build_output_groups(
                    job_id=job_id,
                    out_dir=out_dir,
                    rendered_outputs=rendered_outputs,
                    has_mode_events_fn=_has_mode_events,
                )
                JOBS.update(
                    job_id,
                    output_groups=live_output_groups,
                    output_rows=live_output_rows,
                )

        stage("packaging", 95, "Packaging outputs", "Finalizing outputs...")
        zip_path = out_dir / f"{job_id}_outputs.zip"

        # Write debug JSON artifacts + contact sheets
        try:
            # Quality report
            q = debug.quality_report
            q["render_quality_mode"] = (os.environ.get("RENDER_QUALITY_MODE") or LOCALHOST_RENDER_MODE or "preview")
            q["enable_branding_deband"] = (os.environ.get("ENABLE_BRANDING_DEBAND") or "true")
            q["enable_branding_dither"] = (os.environ.get("ENABLE_BRANDING_DITHER") or "true")
            q["scaling_vertical_filter"] = "scale=-2:1920:flags=lanczos,crop=1080:1920"
            q["scaling_16x9_filter"] = "scale=1920:1080:flags=lanczos:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2"
            q["final_encode"] = {
                "codec": "libx264",
                "preset": "veryfast" if (os.environ.get("RENDER_QUALITY_MODE") or LOCALHOST_RENDER_MODE or "preview") == "preview" else "medium",
                "crf": 20 if (os.environ.get("RENDER_QUALITY_MODE") or LOCALHOST_RENDER_MODE or "preview") == "preview" else 16,
                "pix_fmt": "yuv420p",
                "audio": "aac 192k",
                "movflags": "+faststart",
            }
            norm_dir = out_dir / "_branding_norm"
            intro_norms = sorted(norm_dir.glob("norm_intro_*.mov")) if norm_dir.exists() else []
            trans_norms = sorted(norm_dir.glob("norm_transition_*.mov")) if norm_dir.exists() else []
            outro_norms = sorted(norm_dir.glob("norm_outro_*.mov")) if norm_dir.exists() else []
            intro_norm = intro_norms[0] if intro_norms else None
            trans_norm = trans_norms[0] if trans_norms else None
            outro_norm = outro_norms[0] if outro_norms else None
            q["inputs"] = {
                "source_video": ffprobe_info(video_path),
                "branding_intro_normalized": ffprobe_info(intro_norm) if intro_norm else None,
                "branding_transition_normalized": ffprobe_info(trans_norm) if trans_norm else None,
                "branding_outro_normalized": ffprobe_info(outro_norm) if outro_norm else None,
            }
            q["outputs"] = {
                key: ffprobe_info(path) if path.exists() else None
                for key, path in rendered_outputs.items()
            }
            if rendered_outputs:
                q.setdefault("output_files", {})
                for key, path in rendered_outputs.items():
                    if path.exists():
                        q["output_files"][f"{key}_size_bytes"] = int(path.stat().st_size)
            debug.write_all()
            if LOCALHOST_RENDER_MODE != "preview":
                recap_items = [{"t": float(it.get("t", 0.0)), "label": str(it.get("label/type", ""))} for it in debug.scoring if it.get("output_type") == "recap60" and str(it.get("recap_mode", "full")) == "full"]
                goals_items = [{"t": float(it.get("t", 0.0)), "label": str(it.get("label/type", ""))} for it in debug.scoring if it.get("output_type") == "recap60" and str(it.get("recap_mode", "")) == "goals_attempts"]
                penalty_items = [{"t": float(it.get("t", 0.0)), "label": str(it.get("label/type", ""))} for it in debug.scoring if it.get("output_type") == "recap60" and str(it.get("recap_mode", "")) == "penalties_var_referee"]
                attacks_items = [{"t": float(it.get("t", 0.0)), "label": str(it.get("label/type", ""))} for it in debug.scoring if it.get("output_type") == "recap60" and str(it.get("recap_mode", "")) == "best_attacks"]
                drama_items = [{"t": float(it.get("t", 0.0)), "label": str(it.get("label/type", ""))} for it in debug.scoring if it.get("output_type") == "recap60" and str(it.get("recap_mode", "")) == "drama_emotion"]
                viral_items = [{"t": float(it.get("t", 0.0)), "label": str(it.get("label/type", ""))} for it in debug.scoring if it.get("output_type") == "recap60" and str(it.get("recap_mode", "")) == "viral"]
                make_contact_sheet(video_path=video_path, items=recap_items[:24], out_path=debug_dir / "recap60_contact_sheet.jpg", title="full recap selected beats")
                make_contact_sheet(video_path=video_path, items=goals_items[:24], out_path=debug_dir / "goals_attempts_60s_contact_sheet.jpg", title="goals + attempts selected beats")
                make_contact_sheet(video_path=video_path, items=penalty_items[:24], out_path=debug_dir / "penalties_var_referee_60s_contact_sheet.jpg", title="penalty/var/referee selected beats")
                make_contact_sheet(video_path=video_path, items=attacks_items[:24], out_path=debug_dir / "best_attacks_60s_contact_sheet.jpg", title="best attacks selected beats")
                make_contact_sheet(video_path=video_path, items=drama_items[:24], out_path=debug_dir / "drama_emotion_60s_contact_sheet.jpg", title="drama + emotion selected beats")
                make_contact_sheet(video_path=video_path, items=viral_items[:24], out_path=debug_dir / "viral_moments_60s_contact_sheet.jpg", title="viral moments selected beats")
        except Exception as e:
            logger.warning("Debug artifact generation failed: %s", e)

        # Quality summary for completed page
        goals_in_recap = 0
        reaction_in_recap = 0
        penalty_in_recap = 0
        drama_in_recap = 0
        goals_detected = 0
        penalties_detected = 0
        drama_detected = 0
        try:
            analysis_data = json.loads(analysis_path.read_text(encoding="utf-8"))
            evs = analysis_data.get("events") or []
            for e in evs:
                if not isinstance(e, dict):
                    continue
                fam = str(e.get("primary_family", "") or "")
                st = str(e.get("status", "accepted"))
                if st not in {"accepted", "uncertain"}:
                    continue
                if fam == "goal":
                    goals_detected += 1
                if fam in {"penalty_scored", "penalty_missed", "penalty_saved", "penalty_awarded"}:
                    penalties_detected += 1
                if fam in {"missed_goal", "big_save", "red_card", "yellow_card", "fighting_scene"}:
                    drama_detected += 1
        except Exception:
            pass
        source_removed = len([r for r in debug.removed_segments if r.get("output_type") == "recap60"])
        recap_trans = len([t for t in debug.transition_usage if t.get("output_type") == "recap60" and str(t.get("recap_mode", "full")) == "full"])
        for it in debug.scoring:
            if it.get("output_type") != "recap60":
                continue
            if str(it.get("recap_mode", "full")) != "full":
                continue
            if it.get("contains_goal"):
                goals_in_recap += 1
            if it.get("contains_penalty"):
                penalty_in_recap += 1
            if it.get("contains_reaction"):
                reaction_in_recap += 1
            if str(it.get("label/type", "")) in {"big_chance_or_drama"}:
                drama_in_recap += 1
        outputs_summary = {
            "goals_detected": goals_detected,
            "goals_in_recap60": goals_in_recap,
            "penalties_detected": penalties_detected,
            "penalties_in_recap60": penalty_in_recap,
            "drama_detected": drama_detected,
            "drama_chance_save_in_recap60": drama_in_recap,
            "reaction_shots_in_recap60": reaction_in_recap,
            "source_transitions_removed": source_removed,
            "branded_transitions_recap60": recap_trans,
            "recap_variants_rendered": sorted([k for k, p in rendered_outputs.items() if p.exists()]),
            "debug_dir": f"/files/{job_id}/debug/",
        }

        warnings: list[str] = []
        # Checklist-style validations (best-effort).
        if recap_trans > 3:
            warnings.append(f"Full recap transitions exceed limit: {recap_trans} > 3")
        if goals_detected > 0 and goals_in_recap < max(1, goals_detected):
            warnings.append(f"Recap goals missing: detected={goals_detected} included={goals_in_recap}")
        if drama_detected > 0 and drama_in_recap < 1:
            warnings.append("Recap missing drama/chance/save despite availability")
        if reaction_in_recap < 2 and (goals_detected + drama_detected) > 0:
            warnings.append("Recap reaction shots < 2 (may be boring)")
        if source_removed == 0:
            warnings.append("No source transitions removed (may still be present if detection missed)")
        outputs_summary["warnings"] = warnings
        outputs_summary["job_good"] = bool(len(warnings) == 0)

        transcript_rows = _build_transcript_rows(analysis_data)
        script_txt_path = out_dir / "full_match_script.txt"
        script_txt_path.write_text(
            "\n".join(
                f"[{row['start']} - {row['end']}] {row['speaker']} | {row['event_type']} | {row['text']} | Suggested: {row['suggested_usage']}"
                for row in transcript_rows
            ),
            encoding="utf-8",
        )

        outputs = {
            "zip": f"/zip/{job_id}",
            "script_txt": f"/files/{job_id}/full_match_script.txt",
            "debug_transition_intervals": f"/files/{job_id}/debug/transition_intervals.json",
            "debug_removed_segments": f"/files/{job_id}/debug/removed_segments_report.json",
            "debug_transition_usage": f"/files/{job_id}/debug/transition_usage_report.json",
            "debug_scoring": f"/files/{job_id}/debug/scoring_report.json",
            "debug_quality": f"/files/{job_id}/debug/quality_report.json",
            "debug_recap_sheet": f"/files/{job_id}/debug/recap60_contact_sheet.jpg" if LOCALHOST_RENDER_MODE != "preview" else "",
            "debug_goals_attempts_sheet": f"/files/{job_id}/debug/goals_attempts_60s_contact_sheet.jpg" if LOCALHOST_RENDER_MODE != "preview" else "",
            "debug_penalties_var_referee_sheet": f"/files/{job_id}/debug/penalties_var_referee_60s_contact_sheet.jpg" if LOCALHOST_RENDER_MODE != "preview" else "",
            "debug_best_attacks_sheet": f"/files/{job_id}/debug/best_attacks_60s_contact_sheet.jpg" if LOCALHOST_RENDER_MODE != "preview" else "",
            "debug_drama_emotion_sheet": f"/files/{job_id}/debug/drama_emotion_60s_contact_sheet.jpg" if LOCALHOST_RENDER_MODE != "preview" else "",
            "debug_viral_moments_sheet": f"/files/{job_id}/debug/viral_moments_60s_contact_sheet.jpg" if LOCALHOST_RENDER_MODE != "preview" else "",
        }
        output_groups, output_rows = _build_output_groups(
            job_id=job_id,
            out_dir=out_dir,
            rendered_outputs=rendered_outputs,
            has_mode_events_fn=_has_mode_events,
        )
        for preset_name in active_presets:
            for variant in active_variants:
                out_file = out_dir / preset_name / variant["filename"]
                outputs[f"{preset_name}_{variant['key']}"] = f"/files/{job_id}/{preset_name}/{variant['filename']}" if out_file.exists() else ""

        JOBS.update(job_id, status="done", progress_percent=100, current_stage="Completed", message="Completed.", outputs_ready=True, outputs=outputs, output_groups=output_groups, output_rows=output_rows, transcript_rows=transcript_rows[:240], artifacts=asdict(artifacts), outputs_summary=outputs_summary)
    except Exception as e:
        JOBS.update(job_id, status="error", progress_percent=100, current_stage="Failed", message=str(e), error=str(e), outputs_ready=False)


def main() -> None:
    import uvicorn
    import os

    port = int(os.environ.get("PORT", "8765"))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run("src.webapp:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
