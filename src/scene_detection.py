from __future__ import annotations

import logging
from pathlib import Path

from .models import Scene

logger = logging.getLogger(__name__)


class SceneDetectError(RuntimeError):
    pass


def detect_scenes(video_path: str | Path, *, enabled: bool, threshold: float) -> list[Scene]:
    if not enabled:
        return []
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    try:
        from scenedetect import SceneManager  # type: ignore
        from scenedetect.detectors import ContentDetector  # type: ignore
    except Exception as e:  # pragma: no cover
        raise SceneDetectError(
            "PySceneDetect is not available. Install dependencies or disable scene_detection in config."
        ) from e

    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))

    scene_list = None
    # Newer PySceneDetect APIs prefer open_video; older versions use VideoManager.
    try:
        from scenedetect import open_video  # type: ignore

        video = open_video(str(video_path))
        scene_manager.detect_scenes(video=video)
        scene_list = scene_manager.get_scene_list()
    except Exception:
        scene_list = None

    if scene_list is None:
        try:
            from scenedetect import VideoManager  # type: ignore

            video_manager = VideoManager([str(video_path)])
            try:
                video_manager.start()
                scene_manager.detect_scenes(frame_source=video_manager)
                scene_list = scene_manager.get_scene_list()
            finally:
                video_manager.release()
        except Exception as e:  # pragma: no cover
            raise SceneDetectError(f"Scene detection failed: {e}") from e

    scenes: list[Scene] = []
    for start, end in scene_list:
        scenes.append(Scene(start=start.get_seconds(), end=end.get_seconds()))
    logger.info("Detected scenes=%d (threshold=%.1f).", len(scenes), threshold)
    return scenes
