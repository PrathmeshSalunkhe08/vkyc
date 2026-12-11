"""Candidate ranking, coarse timestamp selection, and failure aggregation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from src.pan_detector import DocumentCandidate
from src.quality_metrics import QualityMetrics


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
