"""Central configuration for the VKYC PAN Card Best-Frame Extractor.

All tunable thresholds, weights, and sampling parameters live here so they can
be calibrated against labelled VKYC recordings rather than hardcoded across
modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Set


def load_dotenv(dotenv_path: Path | None = None) -> None:
    """Load key=value pairs from Langchain/.env into os.environ if not already set."""
    candidates = [dotenv_path] if dotenv_path else [Path(__file__).resolve().parent / ".env", Path(".env")]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        try:
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                cleaned = val.strip().strip('"').strip("'")
                if key and cleaned and key not in os.environ:
                    os.environ[key] = cleaned
        except OSError:
            pass
        break


load_dotenv()


VIDEO_EXTENSIONS: Set[str] = {
    ".mp4", ".m4v", ".mov", ".avi", ".mkv",
    ".webm", ".mpeg", ".mpg", ".wmv", ".flv",
    ".3gp", ".ts", ".mts", ".m2ts", ".vob", ".ogv",
}

# Coarse sampling & temporal refinement
COARSE_SAMPLE_FPS: float = 1.5
REFINEMENT_WINDOW_SECONDS: float = 0.5
MAX_COARSE_CANDIDATES: int = 3
MIN_CANDIDATE_SEPARATION_SECONDS: float = 0.25

# PAN card geometric priors (ISO/IEC 7810 ID-1: 85.60 x 53.98 mm -> ~1.586)
PAN_CARD_ASPECT_RATIO: float = 1.586
MIN_ASPECT_RATIO: float = 1.25
MAX_ASPECT_RATIO: float = 2.05
MIN_DOC_AREA_RATIO: float = 0.03
MAX_DOC_AREA_RATIO: float = 0.90

# Rectified output target dimensions (preserving ~1.586:1 ratio)
RECTIFIED_WIDTH: int = 952
RECTIFIED_HEIGHT: int = 600

# Hard quality acceptance gates (calibrate on representative VKYC recordings)
# Sharpness is measured as Laplacian variance on the rectified/cropped ROI.
MIN_SHARPNESS_RAW: float = 55.0
MIN_SHARPNESS_SCORE: float = 20.0
MIN_DOCUMENT_CONFIDENCE: float = 0.40
MIN_BRIGHTNESS: float = 45.0
MAX_BRIGHTNESS: float = 220.0
MIN_CONTRAST: float = 22.0
MAX_GLARE_PERCENTAGE: float = 12.0
MAX_NOISE_ESTIMATE: float = 35.0
MIN_OVERALL_QUALITY_SCORE: float = 45.0

# Ranking weights (must sum to 1.0)
QUALITY_WEIGHTS: Dict[str, float] = {
    "sharpness": 0.35,
    "document_visibility": 0.20,
    "lighting": 0.15,
    "glare": 0.15,
    "contrast": 0.10,
    "noise": 0.05,
}

# Output options
SAVE_ENHANCED_DERIVATIVE: bool = True
SAVE_CANDIDATE_SUMMARY: bool = True
SAVE_DEBUG_FRAMES: bool = False


@dataclass
class ExtractorConfig:
    """Validated runtime configuration for the extraction pipeline."""

    coarse_sample_fps: float = COARSE_SAMPLE_FPS
    refinement_window_seconds: float = REFINEMENT_WINDOW_SECONDS
    max_coarse_candidates: int = MAX_COARSE_CANDIDATES
    min_candidate_separation_seconds: float = MIN_CANDIDATE_SEPARATION_SECONDS

    pan_card_aspect_ratio: float = PAN_CARD_ASPECT_RATIO
    min_aspect_ratio: float = MIN_ASPECT_RATIO
    max_aspect_ratio: float = MAX_ASPECT_RATIO
    min_doc_area_ratio: float = MIN_DOC_AREA_RATIO
    max_doc_area_ratio: float = MAX_DOC_AREA_RATIO

    rectified_width: int = RECTIFIED_WIDTH
    rectified_height: int = RECTIFIED_HEIGHT

    min_sharpness_raw: float = MIN_SHARPNESS_RAW
    min_sharpness_score: float = MIN_SHARPNESS_SCORE
    min_document_confidence: float = MIN_DOCUMENT_CONFIDENCE
    min_brightness: float = MIN_BRIGHTNESS
    max_brightness: float = MAX_BRIGHTNESS
    min_contrast: float = MIN_CONTRAST
    max_glare_percentage: float = MAX_GLARE_PERCENTAGE
    max_noise_estimate: float = MAX_NOISE_ESTIMATE
    min_overall_quality_score: float = MIN_OVERALL_QUALITY_SCORE

    quality_weights: Dict[str, float] = field(
        default_factory=lambda: dict(QUALITY_WEIGHTS)
    )

    save_enhanced_derivative: bool = SAVE_ENHANCED_DERIVATIVE
    save_candidate_summary: bool = SAVE_CANDIDATE_SUMMARY
    save_debug_frames: bool = SAVE_DEBUG_FRAMES

    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"
    yolo_model_path: Path | None = None
    enable_ocr: bool = True

    # Optional VLM field extraction (opt-in; defaults to local Ollama with RapidOCR fallback)
    enable_vlm_extraction: bool = False
    vlm_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "VLM_BASE_URL",
            os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1/chat/completions"),
        )
    )
    vlm_model: str = field(
        default_factory=lambda: os.environ.get(
            "VLM_MODEL",
            os.environ.get("OLLAMA_MODEL", "qwen2.5vl:3b"),
        )
    )
    vlm_timeout_seconds: float = 120.0

    def validate(self) -> None:
        """Validate configuration bounds and weight sums."""
        if self.coarse_sample_fps <= 0:
            raise ValueError("coarse_sample_fps must be positive.")
        if self.refinement_window_seconds < 0:
            raise ValueError("refinement_window_seconds must be non-negative.")
        if self.max_coarse_candidates < 1:
            raise ValueError("max_coarse_candidates must be at least 1.")
        if not (0 < self.min_doc_area_ratio < self.max_doc_area_ratio <= 1.0):
            raise ValueError("Invalid document area ratio bounds.")
        if not (0 < self.min_aspect_ratio < self.max_aspect_ratio):
            raise ValueError("Invalid aspect ratio bounds.")
        if not (0 <= self.min_brightness < self.max_brightness <= 255):
            raise ValueError("Invalid brightness bounds.")
        if not (0 <= self.max_glare_percentage <= 100):
            raise ValueError("max_glare_percentage must be between 0 and 100.")
        weight_sum = sum(self.quality_weights.values())
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"quality_weights must sum to 1.0 (got {weight_sum:.4f})."
            )
        if self.yolo_model_path is not None and not Path(self.yolo_model_path).exists():
            raise FileNotFoundError(
                f"Configured YOLO model not found: {self.yolo_model_path}"
            )
