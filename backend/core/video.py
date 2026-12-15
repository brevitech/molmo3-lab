"""Bounded video frame extraction using ffmpeg or OpenCV fallback."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2


def extract_video_frames(
    video_path: Path,
    out_dir: Path,
    max_frames: int = 6,
    max_fps: float = 1.0,
) -> list[tuple[float, Path]]:
    """Extract up to `max_frames` evenly spaced frames from `video_path`.

    Returns a list of `(timestamp_seconds, frame_png_path)` tuples.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if (fps > 0 and total_frames > 0) else 0.0

    frames_out: list[tuple[float, Path]] = []
    if total_frames > 0 and duration > 0:
        target_count = min(max_frames, max(1, int(duration * max_fps) + 1))
        indices = sorted(
            {
                min(total_frames - 1, int(round(i * (total_frames - 1) / max(1, target_count - 1))))
                for i in range(target_count)
            }
        )
        for idx_num, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            ts = round(frame_idx / fps, 2)
            dest = out_dir / f"frame_{idx_num:03d}.png"
            cv2.imwrite(str(dest), frame)
            frames_out.append((ts, dest))
        cap.release()
        if frames_out:
            return frames_out

    cap.release()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Could not decode video frames with OpenCV and ffmpeg was not found.")

    pattern = out_dir / "frame_%03d.png"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps={max_fps}",
            "-frames:v",
            str(max_frames),
            str(pattern),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    extracted = sorted(out_dir.glob("frame_*.png"))
    return [(round(i / max_fps, 2), p) for i, p in enumerate(extracted)]
