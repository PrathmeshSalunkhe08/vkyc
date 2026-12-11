"""Document-region image quality metrics, normalization, and hard acceptance gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from config import ExtractorConfig


@dataclass
class QualityMetrics:
    """Measured quality metrics and normalized 0-100 sub-scores for a PAN ROI."""

    # Raw measurements (computed on the rectified inner document ROI)
    sharpness: float  # Variance of Laplacian (intensity^2)
    edge_detail: float  # Mean Sobel gradient magnitude (0..~1020)
    brightness: float  # Mean grayscale intensity (0..255)
    contrast: float  # Grayscale standard deviation (0..127.5)
    glare_percentage: float  # Percentage of inner ROI area in specular glare clusters (0..100)
    noise_estimate: float  # Estimated sensor/compression noise std on flat regions

    document_detection_confidence: float  # 0.0..1.0

    # Normalized 0..100 scores (higher is better)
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
    """Crop a small border margin to exclude warp border artifacts from quality checks."""
    h, w = roi_bgr.shape[:2]
    my = max(1, int(round(h * margin_ratio)))
    mx = max(1, int(round(w * margin_ratio)))
    if h - 2 * my < 16 or w - 2 * mx < 16:
        return roi_bgr
    return roi_bgr[my : h - my, mx : w - mx]


def _estimate_glare_percentage(inner_bgr: np.ndarray) -> float:
    """Estimate percentage of document area obscured by specular glare clusters.

    Ignores isolated tiny bright specks so normal white background pixels or
    small highlights do not falsely reject a readable card.
    """
    hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    bright_mask = ((v >= 242) & (s <= 35)).astype(np.uint8) * 255

    # Morphological opening removes tiny isolated bright pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clusters = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)

    total_pixels = float(inner_bgr.shape[0] * inner_bgr.shape[1])
    if total_pixels <= 0:
        return 0.0
    glare_pixels = float(np.count_nonzero(clusters))
    return (glare_pixels / total_pixels) * 100.0


def _estimate_noise_flat_regions(gray: np.ndarray) -> float:
    """Estimate sensor/compression noise on low-gradient regions.

    By masking out strong edges (printed text and borders), we avoid mistaking
    sharp printed characters for image noise.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    # Low-gradient mask: bottom 60% of gradient magnitudes
    threshold = float(np.percentile(grad_mag, 60))
    flat_mask = grad_mag <= max(threshold, 15.0)

    median_filtered = cv2.medianBlur(gray, 3)
    residual = np.abs(gray.astype(np.float32) - median_filtered.astype(np.float32))

    if np.count_nonzero(flat_mask) < 50:
        return float(np.mean(residual)) * 1.4826
    flat_residuals = residual[flat_mask]
    # Scale MAD-like residual to approximate Gaussian noise sigma
    return float(np.mean(flat_residuals)) * 1.4826


def _normalize_sharpness(lap_var: float, sobel_mean: float) -> float:
    # Combine Laplacian variance (saturating smoothly around ~450) and Sobel detail
    lap_norm = min(100.0, (lap_var / 350.0) * 100.0)
    sobel_norm = min(100.0, (sobel_mean / 45.0) * 100.0)
    return float(np.clip(0.75 * lap_norm + 0.25 * sobel_norm, 0.0, 100.0))


def _normalize_lighting(brightness: float) -> float:
    # Ideal mean brightness around 130; smooth drop-off toward 0 or 255
    dist = abs(brightness - 130.0)
    score = 100.0 - (dist / 110.0) * 100.0
    return float(np.clip(score, 0.0, 100.0))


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

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(laplacian.var())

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

    # Hard quality acceptance gates (separate from ranking score)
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

    passed_gates = len(failure_reasons) == 0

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
        passed_gates=passed_gates,
        failure_reasons=failure_reasons,
    )
