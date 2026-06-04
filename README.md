# Football highlight detection MVP (local-first)

This repo is a **rules-based, interpretable** MVP for detecting football (soccer) highlight moments from a full match broadcast, **segmenting unique events first**, then classifying each event using **user-editable CSV taxonomies**, and exporting ~30s clips with FFmpeg.

It is **football-specific** (scoreboard/clock OCR, scene cuts, replay-like heuristics, crowd loudness spikes, commentary keywords) and is designed for extensibility (future replay-logo detection, card/referee detectors, celebration classifiers, LLM labeling pass).

## What you get

Running one command produces:

- `analysis.json`: eventness timeline + event candidates + event-level classification + debug breakdown
- `events.csv`: ranked unique events (primary family + optional tags)
- `clips/`: exported video clips (unless `--dry-run`)

## Requirements

### System dependencies

- **FFmpeg** (`ffmpeg`, `ffprobe`) in `PATH`
- **Tesseract OCR** in `PATH` (or configure `tesseract_cmd` in YAML)

Optional:
- `whisper.cpp` binary (recommended) or Python `openai-whisper` (heavier)

Install examples:

- macOS (Homebrew): `brew install ffmpeg tesseract`
- Ubuntu/Debian: `sudo apt-get install ffmpeg tesseract-ocr`

This repo can also use a **repo-local** FFmpeg install at `bin/ffmpeg` + `bin/ffprobe` (no PATH changes needed).

### Python

- Python **3.11**

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

Optional extras:

```bash
pip install -e ".[dev]"
pip install -e ".[viz,excel,librosa]"
# whisper (Python) is heavy: pulls torch
pip install -e ".[whisper]"
```

## Quick start

1) Copy and edit the config:

```bash
cp configs/default.yaml configs/local.yaml
```

2) Edit your scoreboard ROI (pixel coordinates) in `configs/local.yaml`:

- `ocr.roi`: `[x, y, w, h]` in **source video pixels**
- For `whisper.cpp`, set `transcription.whispercpp_bin` and `transcription.whispercpp_model` to match your local install/model file.

3) Run (end-to-end):

```bash
python -m src.cli run \
  --video /path/to/match.mp4 \
  --primary-taxonomy taxonomy/primary_families.csv \
  --secondary-taxonomy taxonomy/secondary_tags.csv \
  --config configs/local.yaml \
  --out outputs/run1 \
  --top-n 10
```

Analyze only (writes JSON/CSV, no clips):

```bash
python -m src.cli analyze \
  --video /path/to/match.mp4 \
  --primary-taxonomy taxonomy/primary_families.csv \
  --secondary-taxonomy taxonomy/secondary_tags.csv \
  --config configs/local.yaml \
  --out outputs/analyze1
```

Export clips from an existing `analysis.json` (no re-analysis):

```bash
python -m src.cli export --analysis outputs/analyze1/analysis.json --top-n 10
```

## Localhost UI (Google Drive public links)

If your videos are public ("Anyone with the link"), you can run a simple localhost UI:

```bash
cd /Users/emma/Documents/boo/football-highlight-detector
source /Users/emma/.local/bin/env
source .venv/bin/activate
UV_CACHE_DIR=/Users/emma/Documents/boo/football-highlight-detector/.uv-cache uv pip install -r requirements.txt
python -m src.webapp
```

Open:

- `http://127.0.0.1:8765`

## Render deployment (fastest path today)

This app is now prepared for a simple Render deployment using the included:

- `Dockerfile`
- `render.yaml`

Important:

- This current app shape uses in-memory job state, so for today's fastest launch it should run as a **single web service**.
- Outputs and downloaded videos should live on the attached Render disk via:
  - `STORAGE_ROOT=/opt/render/project/src/storage`
  - `OUTPUTS_DIR=/opt/render/project/src/storage/outputs`
  - `VIDEOS_DIR=/opt/render/project/src/storage/videos`

### Recommended Render setup

1. Push this folder to a GitHub repo.
2. In Render, create a new Blueprint or Web Service from that repo.
3. Use the included `render.yaml`.
4. Keep:
   - plan: `standard` or higher
   - disk mount: `/opt/render/project/src/storage`
   - render mode: `preview` for faster first launch

The included Docker image installs:

- `ffmpeg`
- `tesseract-ocr`

So the service can run this app without needing extra system setup.
## Taxonomy (CSV rules engine)

Taxonomy is loaded from CSV and can be edited without code changes.

This project uses **two taxonomies**:

- `taxonomy/primary_families.csv`: exactly one **primary family** per detected event
- `taxonomy/secondary_tags.csv`: optional descriptive/context **tags** per event (0..N)

### Primary families (`taxonomy/primary_families.csv`)

Columns:

- `family_id`, `family_name`
- `transcript_keywords`, `negative_keywords` (pipe-separated phrases: `goal|what a strike`)
- `audio_cues`, `visual_cues`
- `scoreboard_change_required` (`true/false`)
- `scoreboard_change_bonus` (numeric, 0–100 scale)
- `replay_bonus`, `late_minute_bonus` (`true/false`)
- `min_match_minute`, `max_match_minute`
- `score_weight` (percent multiplier, `0..100`)
- `threshold` (pass threshold, `0..100`)
- `pre_roll_sec`, `post_roll_sec`, `target_clip_sec`
- `enabled` (`true/false`)

### Secondary tags (`taxonomy/secondary_tags.csv`)

Columns:

- `tag_id`, `tag_name`
- `transcript_keywords`, `negative_keywords`
- `audio_cues`, `visual_cues`
- `late_minute_bonus`
- `score_weight`, `threshold`, `enabled`

### Back-compat

The old single-file taxonomy (`taxonomy/football_highlights.csv/.xlsx`) is still supported via `--taxonomy`, but it is treated as **secondary tags** and is deprecated.

- `category_id`, `category_name`
- `transcript_keywords`, `negative_keywords` (pipe-separated: `goal|scores`)
- `audio_cues`, `visual_cues` (reserved for future)
- `scoreboard_change_required` (`true/false`)
- `replay_bonus` (`true/false`)
- `late_minute_bonus` (`true/false`)
- `min_match_minute`, `max_match_minute`
- `score_weight` (percent multiplier, `0..100`)
- `threshold` (per-category pass threshold, `0..100`)
- `pre_roll_sec`, `post_roll_sec`, `target_clip_sec`
- `enabled` (`true/false`)

## How scoring works (v1)

The engine runs in two stages:

1) **Event detection / segmentation**
   - computes an “eventness” score at sub-second resolution (audio spikes + replay-like transitions + OCR score change when available)
   - finds peak clusters and expands boundaries into a unique event segment

2) **Event-level classification**
   - scores **primary families** and selects exactly one winner
   - scores **secondary tags** and attaches 0..N tags above threshold

Scores are **additive and interpretable**; the `events.csv` includes `why_selected`.

## Notes / tips

- OCR quality is highly source-dependent. Start by tuning `ocr.roi` and `ocr.psm`.
- Some broadcasts render the clock/score differently (e.g., with team crests). You may need to adjust ROI and/or parsing regexes in `src/ocr.py`.
- If you don’t want transcription initially, set `transcription.enabled: false` in config.
- If `transcription.enabled: true` but Whisper isn’t installed/configured, the pipeline continues without transcript unless `transcription.strict: true`.

## Development

Run tests:

```bash
pytest
```
