"""Timestamp-aware coarse frame sampling and refinement window merging."""

from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

from src.video_decoder import DecodedFrame, VideoDecoder


def sample_coarse_frames(
    decoder: VideoDecoder,
    target_fps: float,
) -> Iterator[DecodedFrame]:
    """Yield frames from the decoder spaced by approximately 1 / target_fps seconds.

    Uses frame timestamps rather than assuming a constant frame rate.
    """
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
