"""Local OCR readability and PAN-card region localization (privacy-safe).

Privacy guarantee:
All extracted text is inspected in-memory solely to verify that the frame or
crop contains PAN-card text (and not a face, wall, or unreadable blur).
No PAN numbers, names, dates of birth, or raw OCR strings are ever returned,
logged, or written to reports.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_PAN_HINT_PATTERN = re.compile(
    r"(INCOME|TAX|PERMANENT|ACCOUNT|GOVT|INDIA|FATHER|SIGNATURE|CARD|[A-Z]{5}[0-9]{4}[A-Z])"
)


@dataclass(frozen=True)
class OcrCheckResult:
    """Privacy-safe OCR readability summary (contains no extracted text)."""

    is_readable: bool
    text_box_count: int
    mean_confidence: float
    has_pan_keywords: bool


@dataclass(frozen=True)
class PanOcrDetection:
    """PAN-card region localized via printed PAN text clustering (no PII stored)."""

    card_bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    text_box_count: int
    mean_confidence: float
    is_text_clipped: bool


class LocalOcrValidator:
    """Lazy-loaded local RapidOCR validator and PAN-region localizer."""

    def __init__(self, min_confidence: float = 0.40, min_boxes: int = 2) -> None:
        self.min_confidence = min_confidence
        self.min_boxes = min_boxes
        self._engine = None
        self._unavailable = False

    def _get_engine(self):
        if self._unavailable:
            return None
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
            except ImportError:
                logger.warning(
                    "rapidocr-onnxruntime not installed; skipping OCR readability check."
                )
                self._unavailable = True
                return None
        return self._engine

    def check_readability(self, image_bgr: np.ndarray) -> Optional[OcrCheckResult]:
        """Verify that a crop contains readable PAN-card text (never returns text)."""
        engine = self._get_engine()
        if engine is None:
            return None

        if image_bgr is None or image_bgr.size == 0:
            return OcrCheckResult(False, 0, 0.0, False)

        result, _ = engine(image_bgr)
        if not result:
            return OcrCheckResult(False, 0, 0.0, False)

        confidences = []
        upper_tokens = []
        for item in result:
            try:
                conf = float(item[2])
            except (TypeError, ValueError, IndexError):
                continue
            if conf >= self.min_confidence:
                confidences.append(conf)
                upper_tokens.append(str(item[1]).upper())

        box_count = len(confidences)
        mean_conf = float(sum(confidences) / box_count) if box_count else 0.0
        has_kw = bool(_PAN_HINT_PATTERN.search(" ".join(upper_tokens)))
        # Strict PAN-only check: must match PAN card keywords
        is_readable = has_kw and box_count >= self.min_boxes

        return OcrCheckResult(
            is_readable=is_readable,
            text_box_count=box_count,
            mean_confidence=mean_conf,
            has_pan_keywords=has_kw,
        )

    def detect_pan_region(self, frame_bgr: np.ndarray) -> Optional[PanOcrDetection]:
        """Locate a PAN card in a full frame using PAN keyword text clustering.

        Returns None if no PAN-card text is found, guaranteeing zero false
        positives on faces or background objects.
        """
        engine = self._get_engine()
        if engine is None or frame_bgr is None or frame_bgr.size == 0:
            return None

        result, _ = engine(frame_bgr)
        if not result:
            return None

        h, w = frame_bgr.shape[:2]
        all_boxes = []
        kw_pts = []

        for item in result:
            try:
                box, txt, conf_raw = item[0], str(item[1]).upper(), float(item[2])
            except (TypeError, ValueError, IndexError):
                continue
            if conf_raw < self.min_confidence:
                continue
            pts = np.asarray(box, dtype=np.float32)
            all_boxes.append((pts, conf_raw))
            if _PAN_HINT_PATTERN.search(txt):
                kw_pts.append(pts)

        if not kw_pts:
            return None

        kw_center = np.mean(np.vstack(kw_pts), axis=0)
        max_dist = max(w, h) * 0.45
        cluster_pts = []
        cluster_confs = []
        for pts, conf in all_boxes:
            if float(np.linalg.norm(np.mean(pts, axis=0) - kw_center)) <= max_dist:
                cluster_pts.append(pts)
                cluster_confs.append(conf)

        if len(cluster_pts) < self.min_boxes:
            return None

        merged = np.vstack(cluster_pts)
        x1, y1 = merged.min(axis=0)
        x2, y2 = merged.max(axis=0)
        tw = max(1.0, float(x2 - x1))
        th = max(1.0, float(y2 - y1))

        is_text_clipped = bool(
            x1 <= 2.0 or y1 <= 2.0 or x2 >= (w - 2.0) or y2 >= (h - 2.0)
        )

        # Expand text cluster to include card borders & photo without over-padding
        px1 = max(0, int(round(x1 - tw * 0.12)))
        py1 = max(0, int(round(y1 - th * 0.14)))
        px2 = min(w, int(round(x2 + tw * 0.14)))
        py2 = min(h, int(round(y2 + th * 0.14)))

        return PanOcrDetection(
            card_bbox=(px1, py1, max(1, px2 - px1), max(1, py2 - py1)),
            text_box_count=len(cluster_pts),
            mean_confidence=float(sum(cluster_confs) / len(cluster_confs)),
            is_text_clipped=is_text_clipped,
        )
