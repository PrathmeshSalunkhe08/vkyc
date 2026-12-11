"""LangChain and LangGraph tool wrappers for the VKYC PAN Card Best-Frame Extractor.

This module is distributed as ``vkyc_tool.py``.

Exposes:
- ``VkycPanExtractorTool`` (``vkyc_extract_pan_frame``): single-video extraction.
- ``VkycPanBatchTool`` (``vkyc_extract_pan_batch``): batch directory extraction.
- ``VkycExtractAndUpdateDbTool`` (``vkyc_extract_and_update_db``): folder-based
  extraction followed by SQL Server updates.
- ``get_vkyc_tools``: convenience factory returning all VKYC tools ready for
  ``llm.bind_tools(...)`` or LangGraph ``ToolNode(...)``.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, ConfigDict, Field

# Ensure the VKYC project root (parent of src/) is importable when this module
# is loaded from an external LangChain / LangGraph project.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import ExtractorConfig  # noqa: E402
from src.pipeline import discover_videos, process_video  # noqa: E402
from src.db_writer import get_connection_string, update_cust_demog  # noqa: E402


_MAX_CONCURRENT_VIDEOS = 2


class VkycExtractPanFrameInput(BaseModel):
    """Input schema for single-video PAN card best-frame extraction."""

    video_path: str = Field(
        ...,
        description="Path to the input VKYC video file to analyze.",
    )
    output_dir: str = Field(
        default="output",
        description=(
            "Root directory where per-video outputs (best_pan_original.png, "
            "best_pan_enhanced.png, quality_report.json, candidate_summary.csv) "
            "will be written."
        ),
    )
    coarse_sample_fps: Optional[float] = Field(
        default=None,
        gt=0,
        description="Optional override for coarse sampling rate (frames per second).",
    )
    refinement_window_seconds: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "Optional override for temporal refinement half-window in seconds "
            "(0 disables refinement)."
        ),
    )
    save_enhanced: bool = Field(
        default=True,
        description="Whether to save the viewing-only best_pan_enhanced.png derivative.",
    )
    save_csv: bool = Field(
        default=True,
        description="Whether to save candidate_summary.csv.",
    )
    enable_ocr: bool = Field(
        default=True,
        description=(
            "Whether to run local RapidOCR readability verification and "
            "text-guided fallback localization."
        ),
    )
    extract_fields: bool = Field(
        default=False,
        description=(
            "Opt-in: extract PAN number, name, father's name, and date of birth "
            "into extracted_pan_data.json via Ollama VLM (with local RapidOCR fallback)."
        ),
    )
    vlm_base_url: Optional[str] = Field(
        default=None,
        description=(
            "Optional OpenAI-compatible or Ollama VLM endpoint URL override "
            "(default: http://localhost:11434/v1/chat/completions)."
        ),
    )
    vlm_model: Optional[str] = Field(
        default=None,
        description="Optional Ollama/VLM model name override (default: qwen2.5vl:3b).",
    )


class VkycExtractPanBatchInput(BaseModel):
    """Input schema for batch directory PAN card best-frame extraction."""

    input_dir: str = Field(
        ...,
        description="Path to a directory of VKYC videos (or a single video file).",
    )
    output_dir: str = Field(
        default="output",
        description="Root directory where per-video output folders will be saved.",
    )
    recursive: bool = Field(
        default=False,
        description="Whether to recursively search subdirectories for video files.",
    )
    coarse_sample_fps: Optional[float] = Field(
        default=None,
        gt=0,
        description="Optional override for coarse sampling rate (frames per second).",
    )
    refinement_window_seconds: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "Optional override for temporal refinement half-window in seconds "
            "(0 disables refinement)."
        ),
    )
    save_enhanced: bool = Field(
        default=True,
        description="Whether to save best_pan_enhanced.png for each video.",
    )
    save_csv: bool = Field(
        default=True,
        description="Whether to save candidate_summary.csv for each video.",
    )
    enable_ocr: bool = Field(
        default=True,
        description="Whether to run local RapidOCR readability verification.",
    )
    extract_fields: bool = Field(
        default=False,
        description=(
            "Opt-in: extract PAN fields into extracted_pan_data.json for each video."
        ),
    )
    vlm_base_url: Optional[str] = Field(
        default=None,
        description="Optional OpenAI-compatible VLM endpoint URL override.",
    )
    vlm_model: Optional[str] = Field(
        default=None,
        description="Optional VLM model name override.",
    )


def _build_runtime_config(
    base_config: Optional[ExtractorConfig],
    *,
    coarse_sample_fps: Optional[float],
    refinement_window_seconds: Optional[float],
    save_enhanced: bool,
    save_csv: bool,
    enable_ocr: bool,
    extract_fields: bool,
    vlm_base_url: Optional[str],
    vlm_model: Optional[str],
) -> ExtractorConfig:
    """Create a validated ExtractorConfig copy with per-call overrides applied."""
    if base_config is not None:
        cfg = ExtractorConfig(
            coarse_sample_fps=base_config.coarse_sample_fps,
            refinement_window_seconds=base_config.refinement_window_seconds,
            max_coarse_candidates=base_config.max_coarse_candidates,
            min_candidate_separation_seconds=base_config.min_candidate_separation_seconds,
            pan_card_aspect_ratio=base_config.pan_card_aspect_ratio,
            min_aspect_ratio=base_config.min_aspect_ratio,
            max_aspect_ratio=base_config.max_aspect_ratio,
            min_doc_area_ratio=base_config.min_doc_area_ratio,
            max_doc_area_ratio=base_config.max_doc_area_ratio,
            rectified_width=base_config.rectified_width,
            rectified_height=base_config.rectified_height,
            min_sharpness_raw=base_config.min_sharpness_raw,
            min_sharpness_score=base_config.min_sharpness_score,
            min_document_confidence=base_config.min_document_confidence,
            min_brightness=base_config.min_brightness,
            max_brightness=base_config.max_brightness,
            min_contrast=base_config.min_contrast,
            max_glare_percentage=base_config.max_glare_percentage,
            max_noise_estimate=base_config.max_noise_estimate,
            min_overall_quality_score=base_config.min_overall_quality_score,
            quality_weights=dict(base_config.quality_weights),
            save_enhanced_derivative=save_enhanced,
            save_candidate_summary=save_csv,
            save_debug_frames=base_config.save_debug_frames,
            ffmpeg_path=base_config.ffmpeg_path,
            ffprobe_path=base_config.ffprobe_path,
            yolo_model_path=base_config.yolo_model_path,
            enable_ocr=enable_ocr,
            enable_vlm_extraction=extract_fields,
            vlm_base_url=base_config.vlm_base_url,
            vlm_model=base_config.vlm_model,
            vlm_timeout_seconds=base_config.vlm_timeout_seconds,
        )
    else:
        cfg = ExtractorConfig(
            save_enhanced_derivative=save_enhanced,
            save_candidate_summary=save_csv,
            enable_ocr=enable_ocr,
            enable_vlm_extraction=extract_fields,
        )

    if coarse_sample_fps is not None:
        cfg.coarse_sample_fps = coarse_sample_fps
    if refinement_window_seconds is not None:
        cfg.refinement_window_seconds = refinement_window_seconds
    if vlm_base_url is not None:
        cfg.vlm_base_url = vlm_base_url
    if vlm_model is not None:
        cfg.vlm_model = vlm_model

    try:
        cfg.validate()
    except (ValueError, FileNotFoundError) as exc:
        raise ToolException(f"Invalid VKYC extractor configuration: {exc}") from exc
    return cfg


def _collect_artifacts(out_dir: Path) -> Dict[str, str]:
    """Return paths of generated artifact files that exist on disk."""
    artifact_names = {
        "best_pan_original": "best_pan_original.png",
        "best_pan_enhanced": "best_pan_enhanced.png",
        "quality_report": "quality_report.json",
        "candidate_summary": "candidate_summary.csv",
        "extracted_pan_data": "extracted_pan_data.json",
    }
    artifacts: Dict[str, str] = {}
    for key, filename in artifact_names.items():
        candidate = out_dir / filename
        if candidate.is_file():
            artifacts[key] = str(candidate)
    return artifacts


def _format_single_result(
    video_path: Path,
    output_root: Path,
    report: Dict[str, Any],
    include_extracted_data: bool,
) -> Dict[str, Any]:
    """Build a concise, JSON-serializable tool response for one processed video."""
    out_dir = output_root / video_path.stem
    artifacts = _collect_artifacts(out_dir)

    result: Dict[str, Any] = {
        "status": report.get("status"),
        "input_file": report.get("input_file", video_path.name),
        "output_directory": str(out_dir),
        "selection": report.get("selection"),
        "metrics": report.get("metrics"),
        "failure_reasons": report.get("failure_reasons", []),
        "artifacts": artifacts,
    }

    if include_extracted_data and "extracted_pan_data" in artifacts:
        try:
            extracted_path = Path(artifacts["extracted_pan_data"])
            result["extracted_pan_data"] = json.loads(
                extracted_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            pass

    return result


class VkycPanExtractorTool(BaseTool):
    """LangChain/LangGraph tool to extract the clearest PAN-card frame from a VKYC video."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "vkyc_extract_pan_frame"
    description: str = (
        "Analyze a recorded Video KYC (VKYC) video file, detect frames containing "
        "a PAN card, evaluate document-region image quality (sharpness, lighting, "
        "glare, contrast, noise, and optional local OCR readability), and extract "
        "the clearest acceptable original frame. Returns status (SUCCESS, "
        "NO_PAN_DETECTED, NO_ACCEPTABLE_FRAME, INVALID_VIDEO, or PROCESSING_ERROR), "
        "quality metrics, failure reasons, and paths to saved artifacts "
        "(best_pan_original.png, best_pan_enhanced.png, quality_report.json, "
        "and optionally extracted_pan_data.json)."
    )
    args_schema: Type[BaseModel] = VkycExtractPanFrameInput
    default_config: Optional[ExtractorConfig] = None

    def _run(
        self,
        video_path: str,
        output_dir: str = "output",
        coarse_sample_fps: Optional[float] = None,
        refinement_window_seconds: Optional[float] = None,
        save_enhanced: bool = True,
        save_csv: bool = True,
        enable_ocr: bool = True,
        extract_fields: bool = False,
        vlm_base_url: Optional[str] = None,
        vlm_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        in_path = Path(video_path)
        if not in_path.exists():
            raise ToolException(f"Input video file does not exist: {video_path}")
        if not in_path.is_file():
            raise ToolException(f"Input path is not a file: {video_path}")

        cfg = _build_runtime_config(
            self.default_config,
            coarse_sample_fps=coarse_sample_fps,
            refinement_window_seconds=refinement_window_seconds,
            save_enhanced=save_enhanced,
            save_csv=save_csv,
            enable_ocr=enable_ocr,
            extract_fields=extract_fields,
            vlm_base_url=vlm_base_url,
            vlm_model=vlm_model,
        )
        out_root = Path(output_dir)
        report = process_video(in_path, out_root, config=cfg)
        return _format_single_result(
            in_path, out_root, report, include_extracted_data=extract_fields
        )

    async def _arun(
        self,
        video_path: str,
        output_dir: str = "output",
        coarse_sample_fps: Optional[float] = None,
        refinement_window_seconds: Optional[float] = None,
        save_enhanced: bool = True,
        save_csv: bool = True,
        enable_ocr: bool = True,
        extract_fields: bool = False,
        vlm_base_url: Optional[str] = None,
        vlm_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._run,
            video_path=video_path,
            output_dir=output_dir,
            coarse_sample_fps=coarse_sample_fps,
            refinement_window_seconds=refinement_window_seconds,
            save_enhanced=save_enhanced,
            save_csv=save_csv,
            enable_ocr=enable_ocr,
            extract_fields=extract_fields,
            vlm_base_url=vlm_base_url,
            vlm_model=vlm_model,
        )


class VkycPanBatchTool(BaseTool):
    """LangChain/LangGraph tool to batch-process a directory of VKYC videos."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "vkyc_extract_pan_batch"
    description: str = (
        "Batch-process a directory of Video KYC (VKYC) video files to extract "
        "the clearest acceptable PAN-card frame for each video. Returns total "
        "counts and per-video status, quality metrics, failure reasons, and "
        "output artifact paths."
    )
    args_schema: Type[BaseModel] = VkycExtractPanBatchInput
    default_config: Optional[ExtractorConfig] = None

    def _run(
        self,
        input_dir: str,
        output_dir: str = "output",
        recursive: bool = False,
        coarse_sample_fps: Optional[float] = None,
        refinement_window_seconds: Optional[float] = None,
        save_enhanced: bool = True,
        save_csv: bool = True,
        enable_ocr: bool = True,
        extract_fields: bool = False,
        vlm_base_url: Optional[str] = None,
        vlm_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        in_path = Path(input_dir)
        if not in_path.exists():
            raise ToolException(f"Input path does not exist: {input_dir}")

        videos = discover_videos(in_path, recursive=recursive)
        if not videos:
            raise ToolException(f"No supported video files found at: {input_dir}")

        cfg = _build_runtime_config(
            self.default_config,
            coarse_sample_fps=coarse_sample_fps,
            refinement_window_seconds=refinement_window_seconds,
            save_enhanced=save_enhanced,
            save_csv=save_csv,
            enable_ocr=enable_ocr,
            extract_fields=extract_fields,
            vlm_base_url=vlm_base_url,
            vlm_model=vlm_model,
        )

        out_root = Path(output_dir)

        results: List[Dict[str, Any]] = []
        success_count = 0
        for vid in videos:
            report = process_video(vid, out_root, config=cfg)
            formatted = _format_single_result(
                vid, out_root, report, include_extracted_data=extract_fields
            )
            if formatted["status"] == "SUCCESS":
                success_count += 1
            results.append(formatted)

        return {
            "total_videos": len(videos),
            "success_count": success_count,
            "failed_count": len(videos) - success_count,
            "results": results,
        }

    async def _arun(
        self,
        input_dir: str,
        output_dir: str = "output",
        recursive: bool = False,
        coarse_sample_fps: Optional[float] = None,
        refinement_window_seconds: Optional[float] = None,
        save_enhanced: bool = True,
        save_csv: bool = True,
        enable_ocr: bool = True,
        extract_fields: bool = False,
        vlm_base_url: Optional[str] = None,
        vlm_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._run,
            input_dir=input_dir,
            output_dir=output_dir,
            recursive=recursive,
            coarse_sample_fps=coarse_sample_fps,
            refinement_window_seconds=refinement_window_seconds,
            save_enhanced=save_enhanced,
            save_csv=save_csv,
            enable_ocr=enable_ocr,
            extract_fields=extract_fields,
            vlm_base_url=vlm_base_url,
            vlm_model=vlm_model,
        )


class VkycExtractAndUpdateDbInput(BaseModel):
    """Input schema for folder-based VKYC extraction and SQL Server updates."""

    base_folder_path: str = Field(
        ...,
        description=(
            "Common folder containing one subfolder per Partner_Loan_ID. "
            "Each loan folder should contain exactly one supported VKYC video."
        ),
    )
    partner_loan_ids: List[str] = Field(
        ...,
        min_length=1,
        description="Partner_Loan_ID values whose VKYC folders should be processed.",
    )
    vlm_base_url: Optional[str] = Field(
        default=None,
        description=(
            "Optional Ollama/OpenAI-compatible VLM endpoint URL override "
            "(default: http://localhost:11434/v1/chat/completions)."
        ),
    )
    vlm_model: Optional[str] = Field(
        default=None,
        description="Optional Ollama/VLM model name override (default: qwen2.5vl:3b).",
    )


def _write_loan_log(log_path: Path, lines: List[str]) -> None:
    """Overwrite one privacy-preserving log file for a loan ID."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"timestamp={timestamp}\n")
        handle.write("\n".join(lines))
        handle.write("\n")


class VkycExtractAndUpdateDbTool(BaseTool):
    """Extract VKYC PAN fields and update the SQL Server customer row."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "vkyc_extract_and_update_db"
    description: str = (
        "For each Partner_Loan_ID, find its VKYC video under a common folder, "
        "extract PAN name/date of birth/PAN number, and update the matching row "
        "in ksf_loan_onboarding.dbo.Cust_demog. Writes one privacy-preserving "
        "log file per loan under base_folder_path/vkyc_logs."
    )
    args_schema: Type[BaseModel] = VkycExtractAndUpdateDbInput

    def _run(
        self,
        base_folder_path: str,
        partner_loan_ids: List[str],
        vlm_base_url: Optional[str] = None,
        vlm_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        base_path = Path(base_folder_path)
        logs_path = base_path / "vkyc_logs"
        try:
            connection_string = get_connection_string()
            connection_error: Optional[str] = None
        except RuntimeError as exc:
            connection_string = None
            connection_error = str(exc)
        results: List[Dict[str, Any]] = []

        for raw_id in partner_loan_ids:
            loan_id = str(raw_id).strip()
            log_path = logs_path / f"{loan_id}.log"
            loan_folder = base_path / loan_id
            lines = [f"partner_loan_id={loan_id}"]

            if not loan_id:
                lines += ["status=INVALID_PARTNER_LOAN_ID", "reason=Partner_Loan_ID is empty."]
                _write_loan_log(log_path, lines)
                results.append({"partner_loan_id": loan_id, "status": "INVALID_PARTNER_LOAN_ID"})
                continue

            if not loan_folder.is_dir():
                lines += ["status=FOLDER_NOT_FOUND", f"reason=Folder not found: {loan_folder}"]
                _write_loan_log(log_path, lines)
                results.append({"partner_loan_id": loan_id, "status": "FOLDER_NOT_FOUND"})
                continue

            videos = discover_videos(loan_folder, recursive=False)
            if not videos:
                lines += ["status=VIDEO_NOT_FOUND", "reason=No supported VKYC video found in the folder."]
                _write_loan_log(log_path, lines)
                results.append({"partner_loan_id": loan_id, "status": "VIDEO_NOT_FOUND"})
                continue
            if len(videos) > 1:
                lines += [
                    "status=MULTIPLE_VIDEOS_FOUND",
                    f"reason=Expected one VKYC video but found {len(videos)}.",
                ]
                _write_loan_log(log_path, lines)
                results.append({"partner_loan_id": loan_id, "status": "MULTIPLE_VIDEOS_FOUND"})
                continue

            video_path = videos[0]
            output_dir = loan_folder / "vkyc_output"
            config = ExtractorConfig(
                enable_ocr=True,
                enable_vlm_extraction=True,
                save_enhanced_derivative=True,
                save_candidate_summary=True,
            )
            if vlm_base_url is not None:
                config.vlm_base_url = vlm_base_url
            if vlm_model is not None:
                config.vlm_model = vlm_model
            video_output_dir = output_dir / video_path.stem
            # Prevent a failed rerun from reusing a previous extraction JSON.
            extraction_path = video_output_dir / "extracted_pan_data.json"
            extraction_path.unlink(missing_ok=True)
            report = process_video(video_path, output_dir, config=config)

            if report.get("status") != "SUCCESS" or not extraction_path.is_file():
                reasons = ", ".join(report.get("failure_reasons") or []) or "Field extraction was not successful."
                lines += [
                    "status=EXTRACTION_NOT_SUCCESSFUL",
                    f"reason={reasons}",
                    f"video={video_path.name}",
                ]
                _write_loan_log(log_path, lines)
                results.append({
                    "partner_loan_id": loan_id,
                    "status": "EXTRACTION_NOT_SUCCESSFUL",
                    "reason": reasons,
                })
                continue

            try:
                extracted = json.loads(extraction_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                lines += ["status=EXTRACTION_NOT_SUCCESSFUL", f"reason=Could not read extracted JSON: {exc}"]
                _write_loan_log(log_path, lines)
                results.append({"partner_loan_id": loan_id, "status": "EXTRACTION_NOT_SUCCESSFUL"})
                continue

            pan_details = extracted.get("pan_details") or {}
            available = {
                "Vkyc_name": pan_details.get("Name"),
                "Vkyc_dob": pan_details.get("Date of Birth"),
                "Vkyc_pan_no": pan_details.get("ID Number"),
            }
            if not any(isinstance(value, str) and value.strip() for value in available.values()):
                lines += ["status=EXTRACTION_NOT_SUCCESSFUL", "reason=All three extracted fields are null or empty."]
                _write_loan_log(log_path, lines)
                results.append({"partner_loan_id": loan_id, "status": "EXTRACTION_NOT_SUCCESSFUL"})
                continue

            if connection_string is None:
                lines += ["status=DB_UPDATE_FAILED", f"reason={connection_error}"]
                _write_loan_log(log_path, lines)
                results.append({"partner_loan_id": loan_id, "status": "DB_UPDATE_FAILED"})
                continue

            try:
                db_result = update_cust_demog(
                    partner_loan_id=loan_id,
                    extracted=extracted,
                    connection_string=connection_string,
                )
            except Exception as exc:  # database errors become per-loan results/logs
                lines += ["status=DB_UPDATE_FAILED", f"reason={str(exc).splitlines()[0][:500]}"]
                _write_loan_log(log_path, lines)
                results.append({"partner_loan_id": loan_id, "status": "DB_UPDATE_FAILED"})
                continue

            if db_result["status"] == "NOT_FOUND":
                lines += [
                    "status=PARTNER_LOAN_ID_NOT_FOUND",
                    "reason=SQL update affected zero rows.",
                ]
                result_status = "PARTNER_LOAN_ID_NOT_FOUND"
            else:
                updated = ", ".join(db_result["updated_fields"]) or "none"
                null_fields = ", ".join(db_result["null_fields"]) or "none"
                result_status = "SUCCESS" if not db_result["null_fields"] else "PARTIAL_SUCCESS"
                lines += [
                    f"status={result_status}",
                    "reason=Database row updated.",
                    f"updated_fields={updated}",
                    f"null_fields={null_fields}",
                ]

            _write_loan_log(log_path, lines)
            results.append({
                "partner_loan_id": loan_id,
                "status": result_status,
                "database": db_result,
                "artifacts": _collect_artifacts(video_output_dir),
            })

        return {
            "base_folder_path": str(base_path),
            "log_directory": str(logs_path),
            "total_requested": len(partner_loan_ids),
            "results": results,
        }

    async def _arun(
        self,
        base_folder_path: str,
        partner_loan_ids: List[str],
        vlm_base_url: Optional[str] = None,
        vlm_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_VIDEOS)

        async def process_one(loan_id: str) -> Dict[str, Any]:
            async with semaphore:
                batch_result = await asyncio.to_thread(
                    self._run,
                    base_folder_path=base_folder_path,
                    partner_loan_ids=[loan_id],
                    vlm_base_url=vlm_base_url,
                    vlm_model=vlm_model,
                )
                return batch_result["results"][0]

        results = await asyncio.gather(
            *(process_one(loan_id) for loan_id in partner_loan_ids)
        )
        return {
            "base_folder_path": str(Path(base_folder_path)),
            "log_directory": str(Path(base_folder_path) / "vkyc_logs"),
            "total_requested": len(partner_loan_ids),
            "max_concurrent_videos": _MAX_CONCURRENT_VIDEOS,
            "results": list(results),
        }


def get_vkyc_tools(config: Optional[ExtractorConfig] = None) -> List[BaseTool]:
    """Return all VKYC LangChain/LangGraph tools, optionally pre-configured."""
    return [
        VkycPanExtractorTool(default_config=config),
        VkycPanBatchTool(default_config=config),
        VkycExtractAndUpdateDbTool(),
    ]
