"""Command-line entry point for the VKYC PAN Card Best-Frame Extractor."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from config import ExtractorConfig
from src.pipeline import discover_videos, process_video


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract the clearest acceptable original PAN-card frame from VKYC video(s)."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to an input video file or directory of videos.",
    )
    parser.add_argument(
        "--output",
        default="output",
        help="Output root directory (default: output/).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search subdirectories when --input is a directory.",
    )
    parser.add_argument(
        "--coarse-fps",
        type=float,
        default=None,
        help="Override coarse sampling rate (frames per second).",
    )
    parser.add_argument(
        "--refinement-window",
        type=float,
        default=None,
        help="Override temporal refinement half-window in seconds (0 disables refinement).",
    )
    parser.add_argument(
        "--no-enhanced",
        action="store_true",
        help="Do not save the optional best_pan_enhanced.png derivative.",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Do not save candidate_summary.csv.",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable local OCR readability verification.",
    )
    parser.add_argument(
        "--extract-fields",
        action="store_true",
        help="Opt-in: extract PAN fields from both PNGs via Ollama VLM (with local RapidOCR fallback) into extracted_pan_data.json.",
    )
    parser.add_argument(
        "--vlm-base-url",
        default=None,
        help="Override OpenAI-compatible VLM endpoint (default: http://localhost:11434/v1/chat/completions).",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help="Override VLM model name (default: qwen2.5vl:3b).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    config = ExtractorConfig(
        save_enhanced_derivative=not args.no_enhanced,
        save_candidate_summary=not args.no_csv,
        enable_ocr=not args.no_ocr,
        enable_vlm_extraction=args.extract_fields,
    )
    if args.vlm_base_url is not None:
        config.vlm_base_url = args.vlm_base_url
    if args.vlm_model is not None:
        config.vlm_model = args.vlm_model
    if args.coarse_fps is not None:
        config.coarse_sample_fps = args.coarse_fps
    if args.refinement_window is not None:
        config.refinement_window_seconds = args.refinement_window

    try:
        config.validate()
    except (ValueError, FileNotFoundError) as exc:
        logging.error("Invalid configuration: %s", exc)
        return 2

    input_path = Path(args.input)
    output_root = Path(args.output)

    if not input_path.exists():
        logging.error("Input path does not exist: %s", input_path)
        return 2

    videos = discover_videos(input_path, recursive=args.recursive)
    if not videos:
        logging.error("No supported video files found at: %s", input_path)
        return 2

    success_count = 0
    for vid in videos:
        report = process_video(vid, output_root, config=config)
        status = report["status"]
        if status == "SUCCESS":
            success_count += 1
            sel = report["selection"]
            print(
                f"[SUCCESS] {vid.name} -> ts={sel['timestamp_seconds']:.2f}s, "
                f"frame={sel['frame_number']}, score={sel['quality_score']:.1f}"
            )
        else:
            reasons = ", ".join(report.get("failure_reasons") or [])
            print(f"[{status}] {vid.name} -> {reasons}")

    if len(videos) == 1:
        return 0 if success_count == 1 else 1
    return 0 if success_count > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
