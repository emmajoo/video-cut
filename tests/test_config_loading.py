from __future__ import annotations

from pathlib import Path

from src.config import load_config
from src.config import OCRConfig


def test_load_config_accepts_new_ocr_fields(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "version: 1",
                "ocr:",
                "  enabled: true",
                "  roi: [0, 0, 600, 120]",
                "  min_scoreboard_confidence: 0.42",
                "  allow_low_confidence_scoreboard_fallback: false",
                "  debug_export: true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert float(cfg.ocr.min_scoreboard_confidence) == 0.42
    assert bool(cfg.ocr.allow_low_confidence_scoreboard_fallback) is False
    assert bool(cfg.ocr.debug_export) is True


def test_load_config_ignores_unknown_keys(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "version: 1",
                "ocr:",
                "  enabled: true",
                "  roi: [0, 0, 600, 120]",
                "  totally_new_field: 123",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.ocr.enabled is True


def test_ocrconfig_constructor_accepts_new_kwargs() -> None:
    o = OCRConfig(
        enabled=True,
        roi=[0, 0, 600, 120],
        min_scoreboard_confidence=0.3,
        allow_low_confidence_scoreboard_fallback=True,
    )
    assert float(o.min_scoreboard_confidence) == 0.3
    assert bool(o.allow_low_confidence_scoreboard_fallback) is True
