"""Incremental, timestamp-aware video frame decoder."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from src.video_probe import VideoMetadata

logger = logging.getLogger(__name__)


class VideoDecodeError(Exception):
    """Raised when frames cannot be decoded from the source video."""


@dataclass
class DecodedFrame:
    """A single decoded original video frame."""

    frame_number: int
    timestamp_seconds: float
    image: np.ndarray


def _apply_rotation(image: np.ndarray, rotation: int) -> np.ndarray:
    """Rotate image clockwise by 90, 180, or 270 degrees if needed."""
    rot = rotation % 360
    if rot == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


class VideoDecoder:
    """Incremental decoder that reads original source frames without loading the video into RAM."""

    def __init__(
        self,
        metadata: VideoMetadata,
        ffmpeg_path: str = "ffmpeg",
    ) -> None:
        self.metadata = metadata
        self.ffmpeg_path = ffmpeg_path
        self.decoder_name = "opencv"
        self.used_transcode_fallback = False
        self._cap: Optional[cv2.VideoCapture] = None
        self._auto_rotated = True

    def __enter__(self) -> "VideoDecoder":
        self._open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _open(self) -> None:
        cap = cv2.VideoCapture(str(self.metadata.path))
        if not cap.isOpened():
            cap.release()
            raise VideoDecodeError(
                f"Failed to open '{self.metadata.path.name}' for decoding."
            )
        # Check if OpenCV handles orientation automatically
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            try:
                self._auto_rotated = bool(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
            except Exception:
                self._auto_rotated = True
        self._cap = cap

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _maybe_rotate(self, frame: np.ndarray) -> np.ndarray:
        if self.metadata.rotation and not self._auto_rotated:
            return _apply_rotation(frame, self.metadata.rotation)
        return frame

    def iter_frames(
        self,
        start_time: float = 0.0,
        end_time: Optional[float] = None,
    ) -> Iterator[DecodedFrame]:
        """Yield original decoded frames sequentially between start_time and end_time."""
        if self._cap is None:
            self._open()
        assert self._cap is not None

        fallback_fps = self.metadata.fps if self.metadata.fps > 0 else 30.0

        if start_time > 0:
            self._cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000.0)
            ok_peek, _ = self._cap.read()
            peek_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if not ok_peek or (peek_msec / 1000.0) > start_time + 0.5:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                cur_idx = max(0, int(self._cap.get(cv2.CAP_PROP_POS_FRAMES) or 1) - 1)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, cur_idx)
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                break

            pos_frames = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
            frame_idx = max(0, pos_frames - 1)
            pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)

            if pos_msec > 0 or frame_idx == 0:
                ts = pos_msec / 1000.0
            else:
                ts = frame_idx / fallback_fps

            if ts < start_time - 1e-3:
                continue
            if end_time is not None and ts > end_time + 1e-3:
                break

            yield DecodedFrame(
                frame_number=frame_idx,
                timestamp_seconds=ts,
                image=self._maybe_rotate(frame),
            )

    def iter_ffmpeg_raw_frames(
        self,
        start_time: float = 0.0,
        end_time: Optional[float] = None,
    ) -> Iterator[DecodedFrame]:
        """Fallback raw BGR24 frame iterator using FFmpeg subprocess (no re-encode to disk)."""
        self.decoder_name = "ffmpeg_pipe"
        width = self.metadata.width
        height = self.metadata.height
        frame_bytes = width * height * 3
        fps = self.metadata.fps if self.metadata.fps > 0 else 30.0

        cmd = [self.ffmpeg_path, "-v", "error"]
        if start_time > 0:
            cmd.extend(["-ss", f"{start_time:.3f}"])
        cmd.extend(["-i", str(self.metadata.path)])
        if end_time is not None and end_time > start_time:
            cmd.extend(["-t", f"{end_time - start_time:.3f}"])
        cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise VideoDecodeError(
                f"FFmpeg executable '{self.ffmpeg_path}' not found on PATH."
            ) from exc

        assert proc.stdout is not None
        idx = 0
        try:
            while True:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                image = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                ts = start_time + (idx / fps)
                frame_num = int(round(ts * fps))
                yield DecodedFrame(
                    frame_number=frame_num,
                    timestamp_seconds=ts,
                    image=image,
                )
                idx += 1
        finally:
            proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait()
