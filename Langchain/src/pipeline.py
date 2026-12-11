"""End-to-end VKYC PAN card best-frame extraction pipeline."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from config import ExtractorConfig, VIDEO_EXTENSIONS
from src import __version__
from src.frame_quality import (
    ContourPanDetector,
    DocumentCandidate,
    EvaluatedCandidate,
    enhance_for_viewing,
    evaluate_roi_quality,
    rectify_document,
    select_best_candidate,
    select_promising_timestamps,
    summarize_failure_reasons,
)
from src.pan_extractor import LocalOcrValidator
from src.video_io import (
    DecodedFrame,
    VideoDecodeError,
    VideoDecoder,
    VideoMetadata,
    VideoProbeError,
    merge_refinement_windows,
    probe_video,
    sample_coarse_frames,
)

logger = logging.getLogger(__name__)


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


def _evaluate_frame(
    frame: DecodedFrame,
    detector: ContourPanDetector,
    config: ExtractorConfig,
    ocr_validator: Optional[LocalOcrValidator] = None,
) -> Optional[EvaluatedCandidate]:
    """Detect PAN candidates in a frame, rectify/crop, and score quality."""
    import numpy as np

    detections = detector.detect(frame.image)
    best_eval: Optional[EvaluatedCandidate] = None

    for det in detections[:3]:
        persp = rectify_document(
            frame.image,
            det.corners,
            target_width=config.rectified_width,
            target_height=config.rectified_height,
        )
        if not persp.is_valid or persp.image is None:
            cand_eval = EvaluatedCandidate(
                frame_number=frame.frame_number,
                timestamp_seconds=frame.timestamp_seconds,
                rectified_image=None,
                candidate=det,
                metrics=None,
                failure_reasons=[persp.failure_reason or "INVALID_DOCUMENT_GEOMETRY"],
                passed=False,
            )
        else:
            metrics = evaluate_roi_quality(
                persp.image,
                detection_confidence=det.confidence,
                is_partially_occluded=det.is_partially_occluded,
                config=config,
            )
            failure_reasons = list(metrics.failure_reasons)
            passed = metrics.passed_gates

            if passed and ocr_validator is not None:
                ocr_res = ocr_validator.check_readability(persp.image)
                if ocr_res is not None and not ocr_res.is_readable:
                    failure_reasons.append("OCR_UNREADABLE")
                    passed = False

            cand_eval = EvaluatedCandidate(
                frame_number=frame.frame_number,
                timestamp_seconds=frame.timestamp_seconds,
                rectified_image=persp.image,
                candidate=det,
                metrics=metrics,
                failure_reasons=failure_reasons,
                passed=passed,
            )

        if best_eval is None or cand_eval.overall_score > best_eval.overall_score:
            best_eval = cand_eval

    # If contour detector missed or failed OCR (e.g., fingers covering corners),
    # fall back to text-guided PAN-card localization on the full frame.
    if ocr_validator is not None and (best_eval is None or not best_eval.passed):
        ocr_det = ocr_validator.detect_pan_region(frame.image)
        if ocr_det is not None:
            x, y, bw, bh = ocr_det.card_bbox
            crop = frame.image[y : y + bh, x : x + bw].copy()
            h_f, w_f = frame.image.shape[:2]
            corners = np.array(
                [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
                dtype=np.float32,
            )
            conf = float(min(1.0, 0.55 + 0.05 * ocr_det.text_box_count))
            doc_cand = DocumentCandidate(
                corners=corners,
                bbox=(x, y, bw, bh),
                area_ratio=float((bw * bh) / max(1, w_f * h_f)),
                aspect_ratio=float(max(bw, bh) / max(1, min(bw, bh))),
                confidence=conf,
                is_partially_occluded=ocr_det.is_text_clipped,
                detector_type="ocr_text_cluster",
            )
            metrics = evaluate_roi_quality(
                crop,
                detection_confidence=conf,
                is_partially_occluded=ocr_det.is_text_clipped,
                config=config,
            )
            ocr_eval = EvaluatedCandidate(
                frame_number=frame.frame_number,
                timestamp_seconds=frame.timestamp_seconds,
                rectified_image=crop,
                candidate=doc_cand,
                metrics=metrics,
                failure_reasons=list(metrics.failure_reasons),
                passed=metrics.passed_gates,
            )
            if best_eval is None or (ocr_eval.passed and not best_eval.passed) or (
                ocr_eval.passed == best_eval.passed
                and ocr_eval.overall_score > best_eval.overall_score
            ):
                best_eval = ocr_eval

    return best_eval


def process_video(
    video_path: Path | str,
    output_root: Path | str,
    config: Optional[ExtractorConfig] = None,
) -> Dict[str, Any]:
    """Run the full PAN-card best-frame extraction pipeline on one video file."""
    cfg = config or ExtractorConfig()
    cfg.validate()

    in_path = Path(video_path)
    out_dir = Path(output_root) / in_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in ("best_pan_original.png", "best_pan_enhanced.png"):
        stale_file = out_dir / stale_name
        if stale_file.exists():
            stale_file.unlink()

    metadata: Optional[VideoMetadata] = None
    decoder_name = "none"
    used_transcode_fallback = False

    try:
        metadata = probe_video(in_path, ffprobe_path=cfg.ffprobe_path)
    except VideoProbeError as exc:
        logger.error("Invalid video '%s': %s", in_path.name, exc)
        report = build_quality_report(
            status="INVALID_VIDEO",
            input_filename=in_path.name,
            metadata=None,
            config=cfg,
            decoder_name=decoder_name,
            used_transcode_fallback=False,
            selected=None,
            failure_reasons=["INVALID_VIDEO"],
            refinement_enabled=cfg.refinement_window_seconds > 0,
        )
        write_quality_report(report, out_dir / "quality_report.json")
        return report

    detector = ContourPanDetector(cfg)
    ocr_validator = LocalOcrValidator() if cfg.enable_ocr else None
    coarse_candidates: List[EvaluatedCandidate] = []
    refined_candidates: List[EvaluatedCandidate] = []
    evaluated_frames: set[int] = set()
    refinement_enabled = cfg.refinement_window_seconds > 0

    try:
        with VideoDecoder(metadata, ffmpeg_path=cfg.ffmpeg_path) as decoder:
            decoder_name = decoder.decoder_name
            used_transcode_fallback = decoder.used_transcode_fallback

            # Phase 1: Coarse sampling pass
            for frame in sample_coarse_frames(decoder, cfg.coarse_sample_fps):
                evaluated_frames.add(frame.frame_number)
                ev = _evaluate_frame(frame, detector, cfg, ocr_validator=ocr_validator)
                if ev is not None:
                    coarse_candidates.append(ev)

            # Phase 2: Temporal refinement pass around promising timestamps
            if refinement_enabled and coarse_candidates:
                promising_ts = select_promising_timestamps(
                    coarse_candidates,
                    max_candidates=cfg.max_coarse_candidates,
                    min_separation_seconds=cfg.min_candidate_separation_seconds,
                )
                windows = merge_refinement_windows(
                    promising_ts,
                    window_seconds=cfg.refinement_window_seconds,
                    duration_seconds=metadata.duration_seconds,
                )
                for start_ts, end_ts in windows:
                    # Collect un-evaluated frames in the window, rank by fast sharpness,
                    # and run full detection+OCR on the top 5 sharpest frames.
                    window_scored: List[Tuple[float, DecodedFrame]] = []
                    for frame in decoder.iter_frames(start_time=start_ts, end_time=end_ts):
                        if frame.frame_number in evaluated_frames:
                            continue
                        evaluated_frames.add(frame.frame_number)
                        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
                        fast_sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                        window_scored.append((fast_sharp, frame))
                    window_scored.sort(key=lambda pair: pair[0], reverse=True)
                    for _, frame in window_scored[:5]:
                        ev = _evaluate_frame(
                            frame, detector, cfg, ocr_validator=ocr_validator
                        )
                        if ev is not None:
                            refined_candidates.append(ev)

    except (VideoDecodeError, Exception) as exc:
        logger.exception("Processing error on '%s': %s", in_path.name, exc)
        report = build_quality_report(
            status="PROCESSING_ERROR",
            input_filename=in_path.name,
            metadata=metadata,
            config=cfg,
            decoder_name=decoder_name,
            used_transcode_fallback=used_transcode_fallback,
            selected=None,
            failure_reasons=["PROCESSING_ERROR"],
            refinement_enabled=refinement_enabled,
        )
        write_quality_report(report, out_dir / "quality_report.json")
        return report

    all_candidates = coarse_candidates + refined_candidates
    candidates_with_pass: List[Tuple[str, EvaluatedCandidate]] = [
        ("coarse", c) for c in coarse_candidates
    ] + [("refined", c) for c in refined_candidates]

    if cfg.save_candidate_summary and candidates_with_pass:
        write_candidate_summary(candidates_with_pass, out_dir / "candidate_summary.csv")

    if not all_candidates:
        report = build_quality_report(
            status="NO_PAN_DETECTED",
            input_filename=in_path.name,
            metadata=metadata,
            config=cfg,
            decoder_name=decoder_name,
            used_transcode_fallback=used_transcode_fallback,
            selected=None,
            failure_reasons=["NO_PAN_DETECTED"],
            refinement_enabled=refinement_enabled,
        )
        write_quality_report(report, out_dir / "quality_report.json")
        return report

    best = select_best_candidate(all_candidates)
    if best is None or best.rectified_image is None:
        reasons = summarize_failure_reasons(all_candidates) or ["NO_ACCEPTABLE_FRAME"]
        report = build_quality_report(
            status="NO_ACCEPTABLE_FRAME",
            input_filename=in_path.name,
            metadata=metadata,
            config=cfg,
            decoder_name=decoder_name,
            used_transcode_fallback=used_transcode_fallback,
            selected=None,
            failure_reasons=reasons,
            refinement_enabled=refinement_enabled,
        )
        write_quality_report(report, out_dir / "quality_report.json")
        return report

    # Save original evidence image (unmodified)
    orig_path = out_dir / "best_pan_original.png"
    cv2.imwrite(str(orig_path), best.rectified_image)

    # Save optional enhanced viewing derivative
    enh_path: Optional[Path] = None
    if cfg.save_enhanced_derivative:
        enhanced = enhance_for_viewing(best.rectified_image)
        enh_path = out_dir / "best_pan_enhanced.png"
        cv2.imwrite(str(enh_path), enhanced)

    # Optional VLM field extraction (opt-in; stored separately from quality_report.json)
    if cfg.enable_vlm_extraction:
        from src.pan_extractor import VlmExtractionError, extract_from_both_outputs

        try:
            extract_from_both_outputs(
                original_png=orig_path,
                enhanced_png=enh_path,
                output_json_path=out_dir / "extracted_pan_data.json",
                base_url=cfg.vlm_base_url,
                model=cfg.vlm_model,
                timeout_seconds=cfg.vlm_timeout_seconds,
            )
        except VlmExtractionError as exc:
            logger.warning("VLM field extraction skipped/failed: %s", exc)

    report = build_quality_report(
        status="SUCCESS",
        input_filename=in_path.name,
        metadata=metadata,
        config=cfg,
        decoder_name=decoder_name,
        used_transcode_fallback=used_transcode_fallback,
        selected=best,
        failure_reasons=[],
        refinement_enabled=refinement_enabled,
    )
    write_quality_report(report, out_dir / "quality_report.json")
    return report


def discover_videos(input_path: Path, recursive: bool = False) -> List[Path]:
    """Discover video files from a single file path or directory."""
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        return []

    iterator = input_path.rglob("*") if recursive else input_path.iterdir()
    videos = [
        p
        for p in sorted(iterator)
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return videos


def process_batch(
    input_path: Path | str,
    output_root: Path | str,
    config: Optional[ExtractorConfig] = None,
    recursive: bool = False,
) -> List[Dict[str, Any]]:
    """Process one video or a directory of videos independently."""
    cfg = config or ExtractorConfig()
    in_path = Path(input_path)
    videos = discover_videos(in_path, recursive=recursive)
    results: List[Dict[str, Any]] = []

    for vid in videos:
        logger.info("Processing '%s'...", vid.name)
        report = process_video(vid, output_root, config=cfg)
        results.append(report)

    return results
