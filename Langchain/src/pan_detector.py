"""Prototype PAN-card / document region detection.

Note on limitations:
Contour-based quadrilateral detection is a prototype baseline. It can mistake
other rectangular objects (screens, IDs, tables) for a PAN card and can miss
cards with low edge contrast against a similar background. For production,
replace or augment this detector with a trained object/keypoint detector (e.g. YOLO)
trained on authorised PAN-card data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from config import ExtractorConfig
from src.perspective import order_corners, validate_quadrilateral


@dataclass
class DocumentCandidate:
    """A candidate document quadrilateral detected within a video frame."""

    corners: np.ndarray  # shape (4, 2), float32, ordered TL/TR/BR/BL
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    area_ratio: float
    aspect_ratio: float
    confidence: float  # 0.0 - 1.0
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

        # Dual edge maps: standard Canny + adaptive threshold edges for varying lighting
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
            # Inspect largest contours first, capped for performance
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

                # Size prior: cards occupying ~10%..65% of the frame are ideal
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
                # Reject the video frame boundary itself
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
        # Inspect inner 60% center where a face is mostly skin and a card is card-stock + text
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
        # PAN card has light/pastel/cyan-tinted card stock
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
