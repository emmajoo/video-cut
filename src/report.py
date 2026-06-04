from __future__ import annotations

import html
import json
from pathlib import Path

from .models import FootballEvent


def write_html_report(
    out_dir: str | Path,
    *,
    events: list[FootballEvent],
    clips_subdir: str = "clips",
    summary: dict | None = None,
) -> str:
    """
    Write a simple local HTML report for viewing in a browser.
    You can open it directly or serve the folder via `python -m http.server`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.html"
    ocr_debug_link = ""
    try:
        if (out_dir / "ocr_debug" / "index.html").exists():
            ocr_debug_link = '<div class="hint"><a href="ocr_debug/index.html" target="_blank">Open OCR debug gallery</a></div>'
    except Exception:
        ocr_debug_link = ""

    # Status counts
    counts: dict[str, int] = {}
    for e in events:
        st = str(getattr(e, "status", "accepted") or "accepted")
        counts[st] = counts.get(st, 0) + 1
    status_line = ", ".join([f"{k}:{v}" for k, v in sorted(counts.items(), key=lambda kv: kv[0])]) if counts else ""

    rows: list[str] = []
    for e in events:
        clip_rel = f"{clips_subdir}/{e.rank:03d}_{e.primary_family}_{e.clip_start_sec:.0f}-{e.clip_end_sec:.0f}.mp4" if e.rank else ""
        clip_link = f'<a href="{html.escape(clip_rel)}">clip</a>' if clip_rel and e.clip_end_sec > e.clip_start_sec else ""
        tags = ", ".join(e.secondary_tags)
        dbg = ""
        if e.debug:
            try:
                dbg_json = json.dumps(e.debug, ensure_ascii=False, indent=2)
            except Exception:
                dbg_json = str(e.debug)
            dbg = f"<details><summary>debug</summary><pre>{html.escape(dbg_json)}</pre></details>"
        alts = ", ".join([f"{a.get('family')}:{a.get('score'):.1f}" for a in (e.top_alternative_families or []) if isinstance(a, dict) and a.get("family")])
        tag_scores = ", ".join([f"{t.get('tag')}:{t.get('score'):.1f}" for t in (e.tag_scores or []) if isinstance(t, dict) and t.get("tag")])
        sb = ""
        try:
            sb = "uncertain" if bool(((e.debug or {}).get("scoreboard") or {}).get("uncertain", False)) else ("yes" if e.scoreboard_changed_flag else "no")
        except Exception:
            sb = "yes" if e.scoreboard_changed_flag else "no"
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(e.rank or ''))}</td>"
            f"<td>{html.escape(e.event_id)}</td>"
            f"<td>{html.escape(str(getattr(e, 'status', 'accepted')))}</td>"
            f"<td>{html.escape(str(e.primary_family))}</td>"
            f"<td>{html.escape(tags)}</td>"
            f"<td>{e.family_score:.1f}</td>"
            f"<td>{html.escape(alts)}</td>"
            f"<td>{html.escape(tag_scores)}</td>"
            f"<td>{e.start_sec:.2f}</td>"
            f"<td>{e.end_sec:.2f}</td>"
            f"<td>{e.peak_time:.2f}</td>"
            f"<td>{float(e.confidence):.2f}</td>"
            f"<td>{html.escape(' | '.join(e.matched_keywords))}</td>"
            f"<td>{html.escape(e.why_selected)}</td>"
            f"<td>{html.escape(sb)}</td>"
            f"<td>{html.escape(str(getattr(e, 'rejection_reason', '') or ''))}</td>"
            f"<td>{dbg}</td>"
            f"<td>{clip_link}</td>"
            "</tr>"
        )

    summary = summary or {}
    ocr = summary.get("ocr_summary") or {}
    ocr_line = ""
    if ocr:
        ocr_line = (
            f"OCR: total={ocr.get('samples_total', 0)} "
            f"clock_parsed={ocr.get('clock_parsed', 0)} "
            f"score_parsed={ocr.get('score_parsed', 0)} "
            f"avg_conf={ocr.get('avg_confidence', None)}"
        )
        if ocr.get("avg_confidence_clock") is not None or ocr.get("avg_confidence_score") is not None:
            ocr_line += f" (clock_conf={ocr.get('avg_confidence_clock', None)}, score_conf={ocr.get('avg_confidence_score', None)})"

    hint_extra = ""
    if not events and ocr and int(ocr.get("score_parsed", 0) or 0) == 0:
        hint_extra = " OCR score parsing is 0 — tune your ROI (try `roi-preview` / `roi-auto`) or run with relaxed rules."

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Football Highlight Detector Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 24px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; vertical-align: top; }}
    th {{ background: #f6f6f6; text-align: left; }}
    .meta {{ margin-bottom: 16px; color: #444; }}
    .hint {{ margin: 10px 0 18px; color: #666; }}
  </style>
</head>
<body>
  <h1>Football Highlight Detector</h1>
  <div class="meta">
    <div>Events: {len(events)}</div>
    <div>Status: {html.escape(status_line)}</div>
    <div>{html.escape(str(ocr_line))}</div>
    {ocr_debug_link}
    <div class="hint">To view clips in-browser, run: <code>python3 -m http.server 8000</code> inside this output folder and open <code>http://127.0.0.1:8000/report.html</code>.</div>
    <div class="hint">{html.escape(hint_extra)}</div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Rank</th>
        <th>Event</th>
        <th>Status</th>
        <th>Primary</th>
        <th>Tags</th>
        <th>Family Score</th>
        <th>Top Alts</th>
        <th>Tag Scores</th>
        <th>Start</th>
        <th>End</th>
        <th>Peak</th>
        <th>Confidence</th>
        <th>Matched</th>
        <th>Why</th>
        <th>Score Δ</th>
        <th>Reject</th>
        <th>Debug</th>
        <th>Clip</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows) if rows else '<tr><td colspan="18">No events yet. Try lowering peak_threshold or tuning OCR ROI.</td></tr>'}
    </tbody>
  </table>
</body>
</html>
"""

    report_path.write_text(html_doc, encoding="utf-8")
    return str(report_path)
    # Status counts
    counts: dict[str, int] = {}
    for e in events:
        st = str(getattr(e, "status", "accepted") or "accepted")
        counts[st] = counts.get(st, 0) + 1
    status_line = ", ".join([f"{k}:{v}" for k, v in sorted(counts.items(), key=lambda kv: kv[0])])
