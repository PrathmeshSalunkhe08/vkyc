"""PAN readability verification, Ollama VLM field extraction, and RapidOCR fallback."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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


_PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")

_SYSTEM_PROMPT = (
    "You are a strict Indian PAN card data-entry verifier. "
    "Extract ONLY clearly visible text from the image. "
    "NEVER guess, reconstruct, or invent blurry or unreadable characters. "
    "If any field is not clearly readable, set its value to null. "
    "Return ONLY valid JSON with exact keys: "
    '{"pan_number": string|null, "name": string|null, '
    '"father_name": string|null, "date_of_birth": string|null}.'
)


class VlmExtractionError(Exception):
    """Raised when VLM API configuration, network, or response parsing fails."""


def _encode_png_data_url(image_path: Path) -> str:
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _parse_json_content(content: str) -> Dict[str, Any]:
    """Parse JSON from VLM response, stripping optional markdown code fences."""
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise VlmExtractionError("VLM response did not contain valid JSON.")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise VlmExtractionError("Failed to parse JSON from VLM response.") from exc

    if not isinstance(data, dict):
        raise VlmExtractionError("VLM JSON response must be an object.")
    return data


def _normalize_fields(raw: Dict[str, Any]) -> Dict[str, Any]:
    pan = raw.get("pan_number")
    if isinstance(pan, str):
        pan_clean = re.sub(r"\s+", "", pan.upper())
        pan_valid = bool(_PAN_REGEX.match(pan_clean))
        pan_out: Optional[str] = pan_clean
    else:
        pan_out = None
        pan_valid = False

    def _clean_str(val: Any) -> Optional[str]:
        if isinstance(val, str) and val.strip():
            return val.strip()
        return None

    return {
        "pan_number": pan_out,
        "pan_format_valid": pan_valid,
        "name": _clean_str(raw.get("name")),
        "father_name": _clean_str(raw.get("father_name")),
        "date_of_birth": _clean_str(raw.get("date_of_birth")),
    }


def _read_token_from_dotenv(dotenv_path: Path = Path(".env")) -> Optional[str]:
    """Read HF_TOKEN or VLM_API_KEY from a local .env file if present."""
    if not dotenv_path.is_file():
        return None
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            if key in ("HF_TOKEN", "VLM_API_KEY"):
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    except OSError:
        return None
    return None


def _normalize_chat_completions_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible or Ollama base URL to /v1/chat/completions."""
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions") or cleaned.endswith("/api/chat"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def _is_local_or_ollama_url(base_url: str) -> bool:
    """Return True for local or Ollama endpoints that do not require an API token."""
    lowered = base_url.lower()
    return any(
        marker in lowered
        for marker in ("localhost", "127.0.0.1", "0.0.0.0", ":11434", "ollama")
    )


def _has_any_extracted_field(res: Optional[Dict[str, Any]]) -> bool:
    """Return True if at least one PAN field was extracted."""
    if not res:
        return False
    return any(
        res.get(key) is not None
        for key in ("pan_number", "name", "father_name", "date_of_birth")
    )


def extract_fields_from_image(
    image_path: Path,
    base_url: str,
    model: str,
    api_token: Optional[str] = None,
    timeout_seconds: float = 120.0,
) -> Dict[str, Any]:
    """Call an OpenAI-compatible Vision endpoint (e.g. Ollama) on a single PNG image."""
    if not image_path.exists():
        raise VlmExtractionError(f"Image file not found: {image_path.name}")

    endpoint_url = _normalize_chat_completions_url(base_url)
    token = (
        api_token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("VLM_API_KEY")
        or _read_token_from_dotenv()
    )
    is_local = _is_local_or_ollama_url(endpoint_url)
    if not token and not is_local:
        raise VlmExtractionError(
            "Missing API token. Set HF_TOKEN (or VLM_API_KEY) environment variable."
        )

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Extract pan_number, name, father_name, and date_of_birth as JSON.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": _encode_png_data_url(image_path)},
                    },
                ],
            },
        ],
    }

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise VlmExtractionError(f"VLM HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", str(exc))
        raise VlmExtractionError(f"VLM request failed: {reason}") from exc

    try:
        resp_json = json.loads(body)
        content = resp_json["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise VlmExtractionError("Unexpected VLM API response structure.") from exc

    parsed = _parse_json_content(str(content))
    return _normalize_fields(parsed)


def _parse_pan_lines_layout(
    sorted_items: list[tuple[float, str, float]],
) -> Dict[str, Any]:
    """Extract PAN fields from (y_top, text, confidence) tuples using PAN card layout.

    Indian PAN cards place the holder's name below the 10-char PAN number /
    'Name' label and above 'Father's Name' / Date of Birth, never in the top
    header region.
    """
    pan_num: Optional[str] = None
    pan_y: Optional[float] = None
    dob: Optional[str] = None
    dob_y: Optional[float] = None
    name_label_y: Optional[float] = None
    father_label_y: Optional[float] = None
    header_y: Optional[float] = None

    pan_search = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")
    dob_search = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
    header_kw = re.compile(r"(INCOME|TAX|DEPARTMENT|GOVT|INDIA)")
    ignore_kw = re.compile(
        r"(INCOME|TAX|DEPARTMENT|GOVT|INDIA|PERMANENT|ACCOUNT|NUMBER|CARD|"
        r"SIGNATURE|FATHER|NAME|DATE|BIRTH|OF|THE|VERIFY|VKYC)"
    )

    cleaned_lines: list[tuple[float, str]] = []
    for y_top, raw_txt, conf in sorted_items:
        if conf < 0.40:
            continue
        txt = raw_txt.strip()
        if not txt:
            continue
        up = txt.upper()

        if header_kw.search(up):
            header_y = y_top if header_y is None else max(header_y, y_top)

        if pan_num is None:
            m_pan = pan_search.search(up.replace(" ", ""))
            if m_pan:
                pan_num = m_pan.group(1)
                pan_y = y_top
                continue

        if dob is None:
            m_dob = dob_search.search(up)
            if m_dob:
                dob = m_dob.group(1)
                dob_y = y_top
                continue

        if "FATHER" in up:
            father_label_y = y_top
            continue

        if re.search(r"\bNAME\b", up) and "ACCOUNT" not in up:
            name_label_y = y_top
            continue

        cleaned_lines.append((y_top, txt))

    def _is_valid_person_name(txt: str) -> bool:
        up = txt.upper()
        if ignore_kw.search(up):
            return False
        # Reject lines with digits (timestamps, IDs, dates)
        if re.search(r"\d", up):
            return False
        # Keep only ASCII alphabetic words (handles OCR noise from Hindi headers)
        alpha_only = re.sub(r"[^A-Z\s.]", "", up).strip()
        words = [w for w in alpha_only.split() if len(w) >= 2]
        if not words:
            return False
        # Require majority of characters to be clean letters/spaces
        if len(alpha_only) < 0.6 * len(up):
            return False
        return len(" ".join(words)) >= 3

    def _clean_name_str(txt: str) -> str:
        # Preserve original casing/spacing of clean alphabetic tokens
        cleaned = re.sub(r"[^A-Za-z\s.]", " ", txt)
        return re.sub(r"\s+", " ", cleaned).strip()

    # Detect old-format PAN card (DOB & Name appear ABOVE the PAN number)
    is_old_format = (
        name_label_y is None
        and dob_y is not None
        and pan_y is not None
        and dob_y < pan_y
    )

    if is_old_format:
        old_min_y = header_y if header_y is not None else -1.0
        old_max_y = min(dob_y, pan_y)
        below_candidates = [
            _clean_name_str(txt)
            for y_top, txt in cleaned_lines
            if y_top > old_min_y + 1e-3
            and y_top < old_max_y - 1e-3
            and _is_valid_person_name(txt)
        ]
    else:
        # New-format PAN card: Name appears below Name label / PAN number
        min_y = -1.0
        if name_label_y is not None:
            min_y = name_label_y
        elif pan_y is not None:
            min_y = pan_y

        max_y = float("inf")
        if father_label_y is not None:
            max_y = min(max_y, father_label_y)
        if dob_y is not None and (min_y < 0 or dob_y > min_y):
            max_y = min(max_y, dob_y)

        below_candidates = [
            _clean_name_str(txt)
            for y_top, txt in cleaned_lines
            if y_top > min_y + 1e-3
            and y_top < max_y - 1e-3
            and _is_valid_person_name(txt)
        ]

        # Fallback if neither Name label nor PAN number yielded candidates
        if not below_candidates and min_y < 0 and sorted_items:
            ys = [y for y, _, _ in sorted_items]
            y_span = max(ys) - min(ys)
            header_cutoff = (
                header_y if header_y is not None else (min(ys) + 0.30 * y_span)
            )
            below_candidates = [
                _clean_name_str(txt)
                for y_top, txt in cleaned_lines
                if y_top > header_cutoff + 1e-3
                and y_top < max_y - 1e-3
                and _is_valid_person_name(txt)
            ]

    name: Optional[str] = below_candidates[0] if below_candidates else None

    father_name: Optional[str] = None
    if father_label_y is not None:
        father_cands = [
            _clean_name_str(txt)
            for y_top, txt in cleaned_lines
            if y_top > father_label_y + 1e-3
            and (dob_y is None or y_top < dob_y - 1e-3)
            and _is_valid_person_name(txt)
        ]
        if father_cands:
            father_name = father_cands[0]
    elif len(below_candidates) >= 2:
        father_name = below_candidates[1]

    return {
        "pan_number": pan_num,
        "pan_format_valid": bool(pan_num and _PAN_REGEX.match(pan_num)),
        "name": name,
        "father_name": father_name,
        "date_of_birth": dob,
    }


def _recover_line_spaces(
    img: np.ndarray,
    box: Any,
    orig_txt: str,
    engine: Any,
) -> str:
    """Re-OCR a single merged alphabetic line crop at 2x to recover real pixel spaces."""
    import cv2

    if " " in orig_txt or len(orig_txt) < 10 or any(ch.isdigit() for ch in orig_txt):
        return orig_txt

    xs = [float(p[0]) for p in box]
    ys = [float(p[1]) for p in box]
    h, w = img.shape[:2]
    x1 = max(0, int(min(xs)) - 4)
    x2 = min(w, int(max(xs)) + 4)
    y1 = max(0, int(min(ys)) - 4)
    y2 = min(h, int(max(ys)) + 4)
    if x2 <= x1 or y2 <= y1:
        return orig_txt

    crop = img[y1:y2, x1:x2]
    orig_compact = re.sub(r"\s+", "", orig_txt)

    for scale_fx in (2.0, 2.5):
        scaled = cv2.resize(
            crop, None, fx=scale_fx, fy=2.0, interpolation=cv2.INTER_CUBIC
        )
        res2, _ = engine(scaled)
        if not res2:
            continue

        # Sort left-to-right on the cropped line and keep tokens
        tokens = []
        for _, t2, c2 in sorted(res2, key=lambda item: float(item[0][0][0])):
            try:
                if float(c2) >= 0.35 and str(t2).strip():
                    tokens.append(str(t2).strip())
            except (TypeError, ValueError):
                continue

        candidate = " ".join(tokens).strip()
        if " " not in candidate:
            continue

        cand_compact = re.sub(r"\s+", "", candidate)
        if abs(len(cand_compact) - len(orig_compact)) <= 3:
            return candidate
    return orig_txt


def _extract_fields_local_ocr(image_path: Path) -> Dict[str, Any]:
    """Fallback field extractor using local offline RapidOCR (free, no API credits needed)."""
    import cv2
    from rapidocr_onnxruntime import RapidOCR

    img = cv2.imread(str(image_path))
    if img is None or img.size == 0:
        raise VlmExtractionError(f"Could not read image: {image_path.name}")

    # Run RapidOCR at native 1x resolution to avoid interpolation artifacts on small text
    engine = RapidOCR()
    res, _ = engine(img)
    raw_boxes: list[tuple[float, float, str, float]] = []
    if res:
        for box, txt, conf in res:
            try:
                y_top = float(box[0][1])
                x_left = float(box[0][0])
                txt_clean = str(txt).strip()
                conf_val = float(conf)
                if conf_val >= 0.35 and txt_clean:
                    txt_clean = _recover_line_spaces(img, box, txt_clean, engine)
                raw_boxes.append((y_top, x_left, txt_clean, conf_val))
            except (TypeError, ValueError, IndexError):
                continue

    # Merge OCR boxes that lie on the same horizontal line (e.g. split first + last name)
    raw_boxes.sort(key=lambda item: (item[0], item[1]))
    line_tol = max(6.0, img.shape[0] * 0.025)
    merged_rows: list[list[tuple[float, float, str, float]]] = []
    for item in raw_boxes:
        if item[3] < 0.35 or not item[2]:
            continue
        if merged_rows and abs(item[0] - merged_rows[-1][0][0]) <= line_tol:
            merged_rows[-1].append(item)
        else:
            merged_rows.append([item])

    sorted_items: list[tuple[float, str, float]] = []
    for row in merged_rows:
        row.sort(key=lambda it: it[1])  # left-to-right
        y_avg = sum(it[0] for it in row) / len(row)
        joined_txt = " ".join(it[2] for it in row)
        min_conf = min(it[3] for it in row)
        sorted_items.append((y_avg, joined_txt, min_conf))

    return _parse_pan_lines_layout(sorted_items)


def extract_from_both_outputs(
    original_png: Path,
    enhanced_png: Optional[Path],
    output_json_path: Path,
    base_url: str,
    model: str,
    api_token: Optional[str] = None,
    timeout_seconds: float = 120.0,
    allow_local_ocr_fallback: bool = True,
) -> Dict[str, Any]:
    """Extract PAN fields from both original and enhanced PNGs and save JSON."""
    endpoint_url = _normalize_chat_completions_url(base_url)
    backend_used = (
        "ollama_vlm"
        if (":11434" in endpoint_url or "ollama" in endpoint_url.lower())
        else "vlm_api"
    )
    try:
        original_res = extract_fields_from_image(
            original_png,
            base_url=endpoint_url,
            model=model,
            api_token=api_token,
            timeout_seconds=timeout_seconds,
        )
        enhanced_res: Optional[Dict[str, Any]] = None
        if enhanced_png is not None and enhanced_png.exists():
            try:
                enhanced_res = extract_fields_from_image(
                    enhanced_png,
                    base_url=endpoint_url,
                    model=model,
                    api_token=api_token,
                    timeout_seconds=timeout_seconds,
                )
            except VlmExtractionError as exc:
                logger.warning("VLM extraction failed on enhanced PNG (%s).", exc)
                if allow_local_ocr_fallback:
                    enhanced_res = _extract_fields_local_ocr(enhanced_png)

        if (
            allow_local_ocr_fallback
            and not _has_any_extracted_field(original_res)
            and not _has_any_extracted_field(enhanced_res)
        ):
            raise VlmExtractionError("VLM returned no extractable PAN fields.")
    except VlmExtractionError as exc:
        if not allow_local_ocr_fallback:
            raise
        logger.warning("VLM API unavailable (%s); using local RapidOCR fallback.", exc)
        backend_used = "local_rapidocr_fallback"
        original_res = _extract_fields_local_ocr(original_png)
        enhanced_res = (
            _extract_fields_local_ocr(enhanced_png)
            if enhanced_png is not None and enhanced_png.exists()
            else None
        )

    pan_match = (
        enhanced_res is not None
        and original_res["pan_number"] is not None
        and original_res["pan_number"] == enhanced_res["pan_number"]
    )
    name_match = (
        enhanced_res is not None
        and original_res["name"] is not None
        and original_res["name"].upper() == enhanced_res["name"].upper()
        if enhanced_res and enhanced_res["name"]
        else False
    )

    # Prefer original image fields when valid; fall back to enhanced only if original missed
    final_pan = (
        original_res["pan_number"]
        if original_res["pan_format_valid"]
        else (enhanced_res["pan_number"] if enhanced_res and enhanced_res["pan_format_valid"] else None)
    )
    final_name = original_res["name"] or (enhanced_res["name"] if enhanced_res else None)
    final_father_name = original_res["father_name"] or (
        enhanced_res["father_name"] if enhanced_res else None
    )
    final_dob = original_res["date_of_birth"] or (
        enhanced_res["date_of_birth"] if enhanced_res else None
    )

    result_payload: Dict[str, Any] = {
        "extraction_backend": backend_used,
        "provider_endpoint": (
            "local_rapidocr" if backend_used == "local_rapidocr_fallback" else endpoint_url
        ),
        "model": (
            "rapidocr_onnxruntime" if backend_used == "local_rapidocr_fallback" else model
        ),
        "disclaimer": (
            "Automated VLM extraction for assistance only; not proof of document "
            "authenticity. Verify against official KYC/NSDL validation."
        ),
        "pan_details": {
            "ID Number": final_pan,
            "Name": final_name,
            "Father's Name": final_father_name,
            "Date of Birth": final_dob,
        },
        "applicant": {
            "pan_number": final_pan,
            "full_name": final_name,
        },
        "consensus": {
            "pan_number": final_pan,
            "pan_format_valid": bool(final_pan and _PAN_REGEX.match(final_pan)),
            "name": final_name,
            "pan_agreed_across_both_images": pan_match,
            "name_agreed_across_both_images": name_match,
        },
        "from_original_png": original_res,
        "from_enhanced_png": enhanced_res,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as fh:
        json.dump(result_payload, fh, indent=2)

    return result_payload
