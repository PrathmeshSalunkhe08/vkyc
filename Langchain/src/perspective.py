"""Document corner ordering, geometry validation, and perspective rectification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PerspectiveResult:
    """Result of validating quadrilateral corners and rectifying the document."""

    image: Optional[np.ndarray]
    ordered_corners: Optional[np.ndarray]
    is_valid: bool
    failure_reason: Optional[str] = None


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order four 2D points as: top-left, top-right, bottom-right, bottom-left."""
    pts_arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts_arr.sum(axis=1)
    ordered[0] = pts_arr[np.argmin(s)]  # top-left
    ordered[2] = pts_arr[np.argmax(s)]  # bottom-right

    diff = np.diff(pts_arr, axis=1).reshape(-1)
    ordered[1] = pts_arr[np.argmin(diff)]  # top-right
    ordered[3] = pts_arr[np.argmax(diff)]  # bottom-left

    return ordered


def _angle_cos(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p0 - p1
    v2 = p2 - p1
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-6:
        return 1.0
    return float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))


def validate_quadrilateral(
    corners: np.ndarray,
    frame_shape: Tuple[int, int],
    min_edge_px: float = 40.0,
    max_cos_angle: float = 0.65,
) -> Tuple[bool, Optional[str]]:
    """Validate that 4 ordered corners form a plausible, non-degenerate document quad."""
    if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
        return False, "INVALID_DOCUMENT_GEOMETRY"

    # Check distinctness and minimum edge lengths
    edges = [
        float(np.linalg.norm(corners[(i + 1) % 4] - corners[i]))
        for i in range(4)
    ]
    if min(edges) < min_edge_px:
        return False, "INVALID_DOCUMENT_GEOMETRY"

    # Opposite edges should not differ by an extreme factor (severe distortion)
    if max(edges[0], edges[2]) / max(1e-6, min(edges[0], edges[2])) > 2.5:
        return False, "INVALID_DOCUMENT_GEOMETRY"
    if max(edges[1], edges[3]) / max(1e-6, min(edges[1], edges[3])) > 2.5:
        return False, "INVALID_DOCUMENT_GEOMETRY"

    # Must be convex
    contour = corners.reshape(4, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(contour):
        return False, "INVALID_DOCUMENT_GEOMETRY"

    # Check interior angles (reject collapsed/needle quadrilaterals)
    for i in range(4):
        cos_a = abs(_angle_cos(corners[(i - 1) % 4], corners[i], corners[(i + 1) % 4]))
        if cos_a > max_cos_angle:
            return False, "INVALID_DOCUMENT_GEOMETRY"

    # Check within frame bounds (allow tiny subpixel tolerance)
    h, w = frame_shape[:2]
    if (
        np.any(corners[:, 0] < -2.0)
        or np.any(corners[:, 1] < -2.0)
        or np.any(corners[:, 0] > w + 2.0)
        or np.any(corners[:, 1] > h + 2.0)
    ):
        return False, "PARTIALLY_OCCLUDED"

    return True, None


def rectify_document(
    frame: np.ndarray,
    corners: np.ndarray,
    target_width: int = 952,
    target_height: int = 600,
) -> PerspectiveResult:
    """Warp the detected document quadrilateral to a fronto-parallel view.

    Preserves the natural portrait/landscape orientation of the captured quad
    without guessing ambiguous 90/180-degree rotations.
    """
    ordered = order_corners(corners)
    is_valid, reason = validate_quadrilateral(ordered, frame.shape[:2])
    if not is_valid:
        return PerspectiveResult(
            image=None,
            ordered_corners=ordered,
            is_valid=False,
            failure_reason=reason,
        )

    width_top = float(np.linalg.norm(ordered[1] - ordered[0]))
    width_bottom = float(np.linalg.norm(ordered[2] - ordered[3]))
    height_left = float(np.linalg.norm(ordered[3] - ordered[0]))
    height_right = float(np.linalg.norm(ordered[2] - ordered[1]))

    natural_w = 0.5 * (width_top + width_bottom)
    natural_h = 0.5 * (height_left + height_right)

    # Preserve native captured resolution (never upscale evidence before quality checks).
    # Only downscale if the captured card exceeds target_width x target_height.
    if natural_w >= natural_h:
        scale = min(1.0, target_width / max(1.0, natural_w), target_height / max(1.0, natural_h))
    else:
        scale = min(1.0, target_height / max(1.0, natural_w), target_width / max(1.0, natural_h))

    out_w = max(32, int(round(natural_w * scale)))
    out_h = max(32, int(round(natural_h * scale)))

    dst = np.array(
        [
            [0, 0],
            [out_w - 1, 0],
            [out_w - 1, out_h - 1],
            [0, out_h - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(
        frame,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return PerspectiveResult(
        image=warped,
        ordered_corners=ordered,
        is_valid=True,
        failure_reason=None,
    )
