"""Video probing, incremental frame decoding, and timestamp-aware frame sampling."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoProbeError(Exception):
    """Raised when a video file is missing, corrupt, unsupported, or has no video stream."""


class VideoDecodeError(Exception):
    """Raised when frames cannot be decoded from the source video."""


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata describing the first video stream of an input media file."""

    path: Path
    width: int
    height: int
    fps: float
    nominal_fps: Optional[float]
    duration_seconds: float
    frame_count: Optional[int]
    codec: str
    pixel_format: Optional[str]
    rotation: int
    is_vfr: bool
    probe_backend: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metadata for JSON reporting (without sensitive paths)."""
        return {
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 4),
            "nominal_fps": round(self.nominal_fps, 4) if self.nominal_fps else None,
            "duration_seconds": round(self.duration_seconds, 4),
            "frame_count": self.frame_count,
            "codec": self.codec,
            "pixel_format": self.pixel_format,
            "rotation": self.rotation,
            "is_vfr": self.is_vfr,
            "probe_backend": self.probe_backend,
        }


@dataclass
class DecodedFrame:
    """A single decoded original video frame."""

    frame_number: int
    timestamp_seconds: float
    image: np.ndarray


def _parse_rate(rate_str: Optional[str]) -> Optional[float]:
    """Parse an FFprobe rational frame rate string like '30000/1001'."""
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    try:
        val = float(Fraction(rate_str))
        return val if val > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _parse_float(value: Any) -> Optional[float]:
    if value is None or value == "N/A":
        return None
    try:
        parsed = float(value)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _parse_int(value: Any) -> Optional[int]:
    if value is None or value == "N/A":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_rotation(stream: Dict[str, Any]) -> int:
    """Extract display rotation (0, 90, 180, 270) from FFprobe stream metadata."""
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except (TypeError, ValueError):
            pass

    for side_data in stream.get("side_data_list") or []:
        if "rotation" in side_data:
            try:
                return (-int(round(float(side_data["rotation"])))) % 360
            except (TypeError, ValueError):
                pass
    return 0


def _probe_with_ffprobe(video_path: Path, ffprobe_path: str) -> VideoMetadata:
    cmd = [
        ffprobe_path,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "v:0",
        "-count_frames",
        str(video_path),
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        raise VideoProbeError(
            f"FFprobe failed to inspect '{video_path.name}'"
            + (f": {stderr}" if stderr else ".")
        )

    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise VideoProbeError(
            f"FFprobe returned invalid JSON for '{video_path.name}'."
        ) from exc

    streams = payload.get("streams") or []
    if not streams:
        raise VideoProbeError(f"No usable video stream found in '{video_path.name}'.")

    stream = streams[0]
    fmt = payload.get("format") or {}

    width = _parse_int(stream.get("width")) or 0
    height = _parse_int(stream.get("height")) or 0
    if width <= 0 or height <= 0:
        raise VideoProbeError(
            f"Invalid video dimensions ({width}x{height}) in '{video_path.name}'."
        )

    avg_fps = _parse_rate(stream.get("avg_frame_rate"))
    nominal_fps = _parse_rate(stream.get("r_frame_rate"))
    duration = (
        _parse_float(stream.get("duration"))
        or _parse_float(fmt.get("duration"))
        or 0.0
    )
    frame_count = _parse_int(stream.get("nb_frames")) or _parse_int(
        stream.get("nb_read_frames")
    )
    if duration <= 0 and frame_count and avg_fps:
        duration = frame_count / avg_fps

    measured_fps = frame_count / duration if frame_count and duration > 0 else None
    fps = avg_fps or measured_fps or nominal_fps
    if fps is None or fps <= 0:
        raise VideoProbeError(
            f"Could not determine a valid frame rate for '{video_path.name}'."
        )

    if duration <= 0 and frame_count:
        duration = frame_count / fps

    if nominal_fps is not None and nominal_fps > 240.0:
        nominal_fps = None

    is_vfr = False
    if nominal_fps and nominal_fps > 0:
        is_vfr = abs(fps - nominal_fps) / nominal_fps > 0.05

    codec = str(stream.get("codec_name") or "unknown")
    pixel_format = stream.get("pix_fmt")
    rotation = _extract_rotation(stream)

    return VideoMetadata(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        nominal_fps=nominal_fps,
        duration_seconds=duration,
        frame_count=frame_count,
        codec=codec,
        pixel_format=pixel_format,
        rotation=rotation,
        is_vfr=is_vfr,
        probe_backend="ffprobe",
    )


def _decode_fourcc(fourcc_int: int) -> str:
    if fourcc_int <= 0:
        return "unknown"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    cleaned = "".join(c if 32 <= ord(c) <= 126 else "" for c in chars).strip()
    return cleaned.lower() or "unknown"


def _probe_with_opencv(video_path: Path) -> VideoMetadata:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoProbeError(
            f"Cannot open video '{video_path.name}' (corrupt file or unsupported codec)."
        )
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise VideoProbeError(
            f"Invalid video dimensions ({width}x{height}) in '{video_path.name}'."
        )
    if fps <= 0:
        fps = 30.0
        logger.warning(
            "FPS metadata unavailable via OpenCV for '%s'; defaulting to %.1f.",
            video_path.name,
            fps,
        )

    frame_count = frame_count_raw if frame_count_raw > 0 else None
    duration = (frame_count / fps) if frame_count else 0.0

    return VideoMetadata(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        nominal_fps=fps,
        duration_seconds=duration,
        frame_count=frame_count,
        codec=_decode_fourcc(fourcc_int),
        pixel_format=None,
        rotation=0,
        is_vfr=False,
        probe_backend="opencv_fallback",
    )


def probe_video(video_path: Path | str, ffprobe_path: str = "ffprobe") -> VideoMetadata:
    """Validate input path and inspect video stream metadata.

    Prefers FFprobe for accurate container, codec, VFR, and rotation metadata.
    Falls back to OpenCV VideoCapture inspection if FFprobe is not installed.
    """
    path = Path(video_path)
    if not path.exists():
        raise VideoProbeError(f"Input video file does not exist: {path}")
    if not path.is_file():
        raise VideoProbeError(f"Input path is not a file: {path}")
    if path.stat().st_size == 0:
        raise VideoProbeError(f"Input video file is empty: {path.name}")

    try:
        return _probe_with_ffprobe(path, ffprobe_path=ffprobe_path)
    except FileNotFoundError:
        logger.warning(
            "FFprobe executable '%s' not found on PATH; falling back to OpenCV metadata inspection.",
            ffprobe_path,
        )
        return _probe_with_opencv(path)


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


def sample_coarse_frames(
    decoder: VideoDecoder,
    target_fps: float,
) -> Iterator[DecodedFrame]:
    """Yield frames from the decoder spaced by approximately 1 / target_fps seconds."""
    if target_fps <= 0:
        raise ValueError("target_fps must be positive.")

    min_interval = 1.0 / target_fps
    last_selected_ts: float | None = None

    for frame in decoder.iter_frames():
        if (
            last_selected_ts is None
            or (frame.timestamp_seconds - last_selected_ts) >= (min_interval - 1e-4)
        ):
            last_selected_ts = frame.timestamp_seconds
            yield frame


def merge_refinement_windows(
    timestamps: Sequence[float],
    window_seconds: float,
    duration_seconds: float = 0.0,
) -> List[Tuple[float, float]]:
    """Build and merge overlapping [t - w, t + w] temporal refinement windows."""
    if not timestamps:
        return []

    raw_intervals: List[Tuple[float, float]] = []
    for ts in timestamps:
        start = max(0.0, ts - window_seconds)
        end = ts + window_seconds
        if duration_seconds > 0:
            end = min(duration_seconds, end)
        if end >= start:
            raw_intervals.append((start, end))

    if not raw_intervals:
        return []

    raw_intervals.sort(key=lambda pair: pair[0])
    merged: List[Tuple[float, float]] = [raw_intervals[0]]
    for start, end in raw_intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1e-4:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    return merged
