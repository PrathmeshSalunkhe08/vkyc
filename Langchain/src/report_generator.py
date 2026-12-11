"""Machine-readable JSON quality report and CSV candidate summary writers.

Privacy guarantee: reports never contain OCR text, PAN numbers, names,
dates of birth, or other personal identity details.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import ExtractorConfig
from src import __version__
from src.frame_ranker import EvaluatedCandidate
from src.video_probe import VideoMetadata


def build_quality_report(
    status: str,
    input_filename: str,
    metadata: Optional[VideoMetadata],
    config: ExtractorConfig,
    decoder_name: str,
    used_transcode_fallback: bool,
    selected: Optional[EvaluatedCandidate],
    failure_reasons: List[str],
    refinement_enabled: bool = True,
) -> Dict[str, Any]:
    """Construct the structured quality report dictionary."""
    selection_block: Optional[Dict[str, Any]] = None
    metrics_block: Optional[Dict[str, Any]] = None

    if selected is not None and selected.metrics is not None:
        selection_block = {
            "timestamp_seconds": round(selected.timestamp_seconds, 4),
            "frame_number": selected.frame_number,
            "quality_score": round(selected.overall_score, 2),
            "quality_gate_passed": selected.passed,
        }
        metrics_block = selected.metrics.to_report_dict()

    return {
        "status": status,
        "input_file": input_filename,
        "video": metadata.to_dict() if metadata is not None else None,
        "processing": {
            "software_version": __version__,
            "decoder": decoder_name,
            "used_transcode_fallback": used_transcode_fallback,
            "coarse_sampling_fps": config.coarse_sample_fps,
            "refinement_enabled": refinement_enabled,
            "refinement_window_seconds": config.refinement_window_seconds,
        },
        "selection": selection_block,
        "metrics": metrics_block,
        "failure_reasons": failure_reasons,
    }


def write_quality_report(report: Dict[str, Any], output_path: Path) -> Path:
    """Write quality_report.json to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return output_path


def write_candidate_summary(
    candidates_with_pass: List[Tuple[str, EvaluatedCandidate]],
    output_path: Path,
) -> Path:
    """Write candidate_summary.csv with non-PII quality metrics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "pass_type",
        "frame_number",
        "timestamp_seconds",
        "detection_confidence",
        "sharpness",
        "brightness",
        "contrast",
        "glare_percentage",
        "noise_estimate",
        "overall_score",
        "passed_gates",
        "failure_reasons",
    ]

    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for pass_type, cand in candidates_with_pass:
            m = cand.metrics
            writer.writerow(
                {
                    "pass_type": pass_type,
                    "frame_number": cand.frame_number,
                    "timestamp_seconds": round(cand.timestamp_seconds, 4),
                    "detection_confidence": round(cand.candidate.confidence, 4),
                    "sharpness": round(m.sharpness, 2) if m else "",
                    "brightness": round(m.brightness, 2) if m else "",
                    "contrast": round(m.contrast, 2) if m else "",
                    "glare_percentage": round(m.glare_percentage, 2) if m else "",
                    "noise_estimate": round(m.noise_estimate, 2) if m else "",
                    "overall_score": round(m.overall_score, 2) if m else 0.0,
                    "passed_gates": cand.passed,
                    "failure_reasons": ";".join(cand.failure_reasons),
                }
            )
    return output_path
