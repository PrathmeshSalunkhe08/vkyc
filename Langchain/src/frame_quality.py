"""PAN card detection, perspective rectification, quality metrics, ranking, and enhancement."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import ExtractorConfig


# ---------------------------------------------------------------------------
# Perspective rectification & geometry validation
# ---------------------------------------------------------------------------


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
    ordered[0] = pts_arr[np.argmin(s)]
    ordered[2] = pts_arr[np.argmax(s)]

    diff = np.diff(pts_arr, axis=1).reshape(-1)
    ordered[1] = pts_arr[np.argmin(diff)]
    ordered[3] = pts_arr[np.argmax(diff)]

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

    edges = [
        float(np.linalg.norm(corners[(i + 1) % 4] - corners[i]))
        for i in range(4)
    ]
    if min(edges) < min_edge_px:
        return False, "INVALID_DOCUMENT_GEOMETRY"

    if max(edges[0], edges[2]) / max(1e-6, min(edges[0], edges[2])) > 2.5:
        return False, "INVALID_DOCUMENT_GEOMETRY"
    if max(edges[1], edges[3]) / max(1e-6, min(edges[1], edges[3])) > 2.5:
        return False, "INVALID_DOCUMENT_GEOMETRY"

    contour = corners.reshape(4, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(contour):
        return False, "INVALID_DOCUMENT_GEOMETRY"

    for i in range(4):
        cos_a = abs(_angle_cos(corners[(i - 1) % 4], corners[i], corners[(i + 1) % 4]))
        if cos_a > max_cos_angle:
            return False, "INVALID_DOCUMENT_GEOMETRY"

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
    """Warp the detected document quadrilateral to a fronto-parallel view."""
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

    if natural_w >= natural_h:
        scale = min(1.0, target_width / max(1.0, natural_w), target_height / max(1.0, natural_h))
    else:
        scale = min(1.0, target_height / max(1.0, natural_w), target_width / max(1.0, natural_h))

    out_w = max(32, int(round(natural_w * scale)))
    out_h = max(32, int(round(natural_h * scale)))

    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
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


# ---------------------------------------------------------------------------
# PAN-card / document region detector
# ---------------------------------------------------------------------------


@dataclass
class DocumentCandidate:
    """A candidate document quadrilateral detected within a video frame."""

    corners: np.ndarray
    bbox: Tuple[int, int, int, int]
    area_ratio: float
    aspect_ratio: float
    confidence: float
    is_partially_occluded: bool
    detector_type: str = "contour_prototype"


class ContourPanDetector:
    """OpenCV contour- and geometry-based prototype document detector."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config

    def detect(self, frame: np.ndarray) -> List[DocumentCandidate]:
        """Detect and rank plausible PAN-card quadrilaterals in a BGR frame."""
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        frame_area = float(h * w)
        if frame_area <= 0:
            return []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        edges_canny = cv2.Canny(blurred, 40, 130)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges_closed = cv2.morphologyEx(edges_canny, cv2.MORPH_CLOSE, kernel)

        thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            5,
        )
        thresh_closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        candidates: List[DocumentCandidate] = []
        seen_centers: List[Tuple[float, float, float]] = []

        for edge_map in (edges_closed, thresh_closed):
            contours, _ = cv2.findContours(
                edge_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:25]

            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                area_ratio = area / frame_area
                if not (
                    self.config.min_doc_area_ratio
                    <= area_ratio
                    <= self.config.max_doc_area_ratio
                ):
                    continue

                peri = cv2.arcLength(cnt, True)
                if peri <= 0:
                    continue

                approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
                if len(approx) != 4:
                    continue

                ordered = order_corners(approx.reshape(4, 2))
                is_valid, _ = validate_quadrilateral(ordered, (h, w))
                if not is_valid:
                    continue

                rect = cv2.minAreaRect(cnt)
                rw, rh = rect[1]
                if rw <= 1 or rh <= 1:
                    continue
                aspect_ratio = max(rw, rh) / min(rw, rh)
                if not (
                    self.config.min_aspect_ratio
                    <= aspect_ratio
                    <= self.config.max_aspect_ratio
                ):
                    continue

                rectangularity = min(1.0, area / max(1.0, rw * rh))
                aspect_err = abs(aspect_ratio - self.config.pan_card_aspect_ratio)
                aspect_score = max(0.0, 1.0 - (aspect_err / 0.55))

                if area_ratio < 0.08:
                    size_score = area_ratio / 0.08
                elif area_ratio > 0.75:
                    size_score = max(0.2, (1.0 - area_ratio) / 0.25)
                else:
                    size_score = 1.0

                confidence = float(
                    np.clip(
                        0.45 * aspect_score
                        + 0.35 * rectangularity
                        + 0.20 * size_score,
                        0.0,
                        1.0,
                    )
                )

                x, y, bw, bh = cv2.boundingRect(ordered.astype(np.int32))
                border_margin = 3
                touches_left = x <= border_margin
                touches_top = y <= border_margin
                touches_right = (x + bw) >= (w - border_margin)
                touches_bottom = (y + bh) >= (h - border_margin)
                borders_touched = sum(
                    (touches_left, touches_top, touches_right, touches_bottom)
                )
                if borders_touched >= 3 and area_ratio > 0.65:
                    continue

                is_occluded = borders_touched > 0
                if is_occluded:
                    confidence *= 0.65

                edge_support = self._edge_support_score(ordered, edges_canny)
                if edge_support < 0.48:
                    continue

                crop = frame[max(0, y) : min(h, y + bh), max(0, x) : min(w, x + bw)]
                if not self._looks_like_printed_card(crop):
                    continue

                confidence = float(
                    np.clip(0.75 * confidence + 0.25 * edge_support, 0.0, 1.0)
                )

                cx = x + bw / 2.0
                cy = y + bh / 2.0
                if self._is_duplicate(cx, cy, area, seen_centers):
                    continue
                seen_centers.append((cx, cy, area))

                candidates.append(
                    DocumentCandidate(
                        corners=ordered,
                        bbox=(x, y, bw, bh),
                        area_ratio=area_ratio,
                        aspect_ratio=aspect_ratio,
                        confidence=confidence,
                        is_partially_occluded=is_occluded,
                        detector_type="contour_prototype",
                    )
                )

        candidates.sort(key=lambda c: c.confidence, reverse=True)
        return candidates

    @staticmethod
    def _edge_support_score(ordered_corners: np.ndarray, edges_canny: np.ndarray) -> float:
        """Measure how well the 4 polygon sides align with actual Canny edges."""
        h, w = edges_canny.shape[:2]
        side_scores: List[float] = []
        for i in range(4):
            p1 = ordered_corners[i]
            p2 = ordered_corners[(i + 1) % 4]
            hits = 0
            samples = 20
            for t in np.linspace(0.05, 0.95, samples):
                px = int(round(p1[0] * (1.0 - t) + p2[0] * t))
                py = int(round(p1[1] * (1.0 - t) + p2[1] * t))
                y0, y1 = max(0, py - 2), min(h, py + 3)
                x0, x1 = max(0, px - 2), min(w, px + 3)
                if np.any(edges_canny[y0:y1, x0:x1] > 0):
                    hits += 1
            side_scores.append(hits / float(samples))
        if sum(1 for s in side_scores if s >= 0.25) < 3:
            return 0.0
        return float(sum(side_scores) / 4.0)

    @staticmethod
    def _looks_like_printed_card(crop_bgr: np.ndarray) -> bool:
        """Reject human faces/skin and dark/featureless blobs; require card-like appearance."""
        if crop_bgr.size == 0:
            return False
        ch, cw = crop_bgr.shape[:2]
        y0, y1 = int(ch * 0.2), max(int(ch * 0.8), int(ch * 0.2) + 1)
        x0, x1 = int(cw * 0.2), max(int(cw * 0.8), int(cw * 0.2) + 1)
        center = crop_bgr[y0:y1, x0:x1]
        if center.size == 0:
            return False

        ycrcb = cv2.cvtColor(center, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
        if float(np.mean(skin_mask)) > 0.25:
            return False

        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        card_stock = (hsv[:, :, 2] >= 130) & (hsv[:, :, 1] <= 95)
        if float(np.mean(card_stock)) < 0.20:
            return False

        return True

    @staticmethod
    def _is_duplicate(
        cx: float,
        cy: float,
        area: float,
        seen: List[Tuple[float, float, float]],
    ) -> bool:
        for scx, scy, sarea in seen:
            dist = ((cx - scx) ** 2 + (cy - scy) ** 2) ** 0.5
            area_diff = abs(area - sarea) / max(1.0, max(area, sarea))
            if dist < 25.0 and area_diff < 0.20:
                return True
        return False


# ---------------------------------------------------------------------------
# Quality metrics & hard acceptance gates
# ---------------------------------------------------------------------------


@dataclass
class QualityMetrics:
    """Measured quality metrics and normalized 0-100 sub-scores for a PAN ROI."""

    sharpness: float
    edge_detail: float
    brightness: float
    contrast: float
    glare_percentage: float
    noise_estimate: float
    document_detection_confidence: float

    sharpness_score: float
    document_visibility_score: float
    lighting_score: float
    glare_score: float
    contrast_score: float
    noise_score: float
    overall_score: float

    passed_gates: bool
    failure_reasons: List[str]

    def to_report_dict(self) -> Dict[str, Any]:
        """Serialize metrics for quality_report.json with units/scales documented."""
        return {
            "sharpness": round(self.sharpness, 2),
            "edge_detail": round(self.edge_detail, 2),
            "brightness": round(self.brightness, 2),
            "contrast": round(self.contrast, 2),
            "glare_percentage": round(self.glare_percentage, 2),
            "noise_estimate": round(self.noise_estimate, 2),
            "document_detection_confidence": round(
                self.document_detection_confidence, 4
            ),
            "normalized_scores_0_to_100": {
                "sharpness_score": round(self.sharpness_score, 2),
                "document_visibility_score": round(self.document_visibility_score, 2),
                "lighting_score": round(self.lighting_score, 2),
                "glare_score": round(self.glare_score, 2),
                "contrast_score": round(self.contrast_score, 2),
                "noise_score": round(self.noise_score, 2),
                "overall_score": round(self.overall_score, 2),
            },
        }


def _extract_inner_roi(roi_bgr: np.ndarray, margin_ratio: float = 0.05) -> np.ndarray:
    h, w = roi_bgr.shape[:2]
    my = max(1, int(round(h * margin_ratio)))
    mx = max(1, int(round(w * margin_ratio)))
    if h - 2 * my < 16 or w - 2 * mx < 16:
        return roi_bgr
    return roi_bgr[my : h - my, mx : w - mx]


def _estimate_glare_percentage(inner_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    bright_mask = ((v >= 242) & (s <= 35)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clusters = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)
    total_pixels = float(inner_bgr.shape[0] * inner_bgr.shape[1])
    if total_pixels <= 0:
        return 0.0
    return (float(np.count_nonzero(clusters)) / total_pixels) * 100.0


def _estimate_noise_flat_regions(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    threshold = float(np.percentile(grad_mag, 60))
    flat_mask = grad_mag <= max(threshold, 15.0)
    median_filtered = cv2.medianBlur(gray, 3)
    residual = np.abs(gray.astype(np.float32) - median_filtered.astype(np.float32))
    if np.count_nonzero(flat_mask) < 50:
        return float(np.mean(residual)) * 1.4826
    return float(np.mean(residual[flat_mask])) * 1.4826


def _normalize_sharpness(lap_var: float, sobel_mean: float) -> float:
    lap_norm = min(100.0, (lap_var / 350.0) * 100.0)
    sobel_norm = min(100.0, (sobel_mean / 45.0) * 100.0)
    return float(np.clip(0.75 * lap_norm + 0.25 * sobel_norm, 0.0, 100.0))


def _normalize_lighting(brightness: float) -> float:
    dist = abs(brightness - 130.0)
    return float(np.clip(100.0 - (dist / 110.0) * 100.0, 0.0, 100.0))


def _normalize_contrast(contrast: float) -> float:
    return float(np.clip((contrast / 65.0) * 100.0, 0.0, 100.0))


def _normalize_glare(glare_pct: float) -> float:
    return float(np.clip(100.0 - (glare_pct * 5.0), 0.0, 100.0))


def _normalize_noise(noise_est: float) -> float:
    return float(np.clip(100.0 - (noise_est * 2.5), 0.0, 100.0))


def evaluate_roi_quality(
    roi_bgr: np.ndarray,
    detection_confidence: float,
    is_partially_occluded: bool,
    config: ExtractorConfig,
) -> QualityMetrics:
    """Compute all quality metrics, normalized scores, and hard gate decisions on a PAN ROI."""
    inner = _extract_inner_roi(roi_bgr)
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_detail = float(np.mean(cv2.magnitude(gx, gy)))

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    glare_percentage = _estimate_glare_percentage(inner)
    noise_estimate = _estimate_noise_flat_regions(gray)

    sharpness_score = _normalize_sharpness(sharpness, edge_detail)
    visibility_score = float(np.clip(detection_confidence * 100.0, 0.0, 100.0))
    lighting_score = _normalize_lighting(brightness)
    glare_score = _normalize_glare(glare_percentage)
    contrast_score = _normalize_contrast(contrast)
    noise_score = _normalize_noise(noise_estimate)

    w = config.quality_weights
    overall_score = float(
        np.clip(
            w["sharpness"] * sharpness_score
            + w["document_visibility"] * visibility_score
            + w["lighting"] * lighting_score
            + w["glare"] * glare_score
            + w["contrast"] * contrast_score
            + w["noise"] * noise_score,
            0.0,
            100.0,
        )
    )

    failure_reasons: List[str] = []
    if is_partially_occluded:
        failure_reasons.append("PARTIALLY_OCCLUDED")
    if detection_confidence < config.min_document_confidence:
        failure_reasons.append("LOW_DOCUMENT_VISIBILITY")
    if brightness < config.min_brightness:
        failure_reasons.append("TOO_DARK")
    if brightness > config.max_brightness:
        failure_reasons.append("OVEREXPOSED")
    if glare_percentage > config.max_glare_percentage:
        failure_reasons.append("EXCESSIVE_GLARE")
    if (
        sharpness < config.min_sharpness_raw
        or sharpness_score < config.min_sharpness_score
    ):
        failure_reasons.append("LOW_SHARPNESS")
    if contrast < config.min_contrast:
        failure_reasons.append("LOW_CONTRAST")
    if noise_estimate > config.max_noise_estimate:
        failure_reasons.append("HIGH_NOISE")
    if overall_score < config.min_overall_quality_score and not failure_reasons:
        failure_reasons.append("LOW_SHARPNESS")

    return QualityMetrics(
        sharpness=sharpness,
        edge_detail=edge_detail,
        brightness=brightness,
        contrast=contrast,
        glare_percentage=glare_percentage,
        noise_estimate=noise_estimate,
        document_detection_confidence=detection_confidence,
        sharpness_score=sharpness_score,
        document_visibility_score=visibility_score,
        lighting_score=lighting_score,
        glare_score=glare_score,
        contrast_score=contrast_score,
        noise_score=noise_score,
        overall_score=overall_score,
        passed_gates=len(failure_reasons) == 0,
        failure_reasons=failure_reasons,
    )


# ---------------------------------------------------------------------------
# Candidate ranking & failure summarization
# ---------------------------------------------------------------------------


@dataclass
class EvaluatedCandidate:
    """A detected document candidate paired with its rectified image and quality metrics."""

    frame_number: int
    timestamp_seconds: float
    rectified_image: Optional[np.ndarray]
    candidate: DocumentCandidate
    metrics: Optional[QualityMetrics]
    failure_reasons: List[str]
    passed: bool

    @property
    def overall_score(self) -> float:
        return self.metrics.overall_score if self.metrics is not None else 0.0


def select_promising_timestamps(
    candidates: List[EvaluatedCandidate],
    max_candidates: int = 5,
    min_separation_seconds: float = 0.25,
) -> List[float]:
    """Select top-scoring coarse timestamps with minimum temporal separation."""
    valid_scored = [c for c in candidates if c.metrics is not None]
    if not valid_scored:
        return []

    ordered = sorted(
        valid_scored,
        key=lambda c: (c.passed, c.overall_score),
        reverse=True,
    )
    selected: List[float] = []
    for cand in ordered:
        ts = cand.timestamp_seconds
        if all(abs(ts - prev) >= min_separation_seconds for prev in selected):
            selected.append(ts)
            if len(selected) >= max_candidates:
                break
    return sorted(selected)


def select_best_candidate(
    candidates: List[EvaluatedCandidate],
) -> Optional[EvaluatedCandidate]:
    """Return the highest-scoring candidate that passed all hard quality gates."""
    passing = [c for c in candidates if c.passed and c.rectified_image is not None]
    if not passing:
        return None
    return max(passing, key=lambda c: c.overall_score)


def summarize_failure_reasons(candidates: List[EvaluatedCandidate]) -> List[str]:
    """Aggregate unique failure reasons ordered from most frequent to least frequent."""
    counts: Counter[str] = Counter()
    for cand in candidates:
        for reason in cand.failure_reasons:
            counts[reason] += 1
    return [reason for reason, _ in counts.most_common()]


# ---------------------------------------------------------------------------
# Viewing-only enhancement
# ---------------------------------------------------------------------------


def enhance_for_viewing(image_bgr: np.ndarray) -> np.ndarray:
    """Create a mildly enhanced viewing derivative without generative alteration."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Cannot enhance an empty image.")

    denoised = cv2.fastNlMeansDenoisingColored(
        image_bgr.copy(), None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21
    )
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    contrast_bgr = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(contrast_bgr, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(contrast_bgr, 1.20, blurred, -0.20, 0)
