from __future__ import annotations

import json
from pathlib import Path

from src.transcription import load_transcript_json


def test_load_transcript_json_whispercpp_transcription_array(tmp_path: Path) -> None:
    p = tmp_path / "t.json"
    data = {
        "transcription": [
            {"offsets": {"from": 0, "to": 1500}, "text": "Hello."},
            {"offsets": {"from": 1500, "to": 3000}, "text": "Goal! He scores."},
        ]
    }
    p.write_text(json.dumps(data), encoding="utf-8")
    segs = load_transcript_json(p)
    assert len(segs) == 2
    assert segs[0].start == 0.0 and segs[0].end == 1.5
    assert "scores" in segs[1].text.lower()

