# VKYC PAN Card Best-Frame Extractor

This project analyzes recorded Video KYC (VKYC) videos, finds frames that appear to contain an Indian PAN card, evaluates document image quality, and saves the clearest acceptable original frame.

It can be used in two ways:

1. As a standalone command-line application.
2. As a pair of LangChain tools inside a larger LangGraph or agentic-AI application.

The extractor is a document-quality and frame-selection component. It does not prove that a PAN card is authentic and should be combined with the organisation's official KYC/PAN validation process.

## What the project does

For each input video, the pipeline:

1. Probes the video and reads its duration, frame rate, and dimensions.
2. Samples frames coarsely to find likely PAN-card views.
3. Detects rectangular document regions using contour and geometry checks.
4. Refines promising timestamps on the original video frames.
5. Rectifies the document perspective when four valid corners are available.
6. Scores sharpness, visibility, brightness, contrast, glare, noise, and optional OCR readability.
7. Saves the best acceptable original frame and a separate viewing-only enhanced derivative.
8. Writes a quality report and a candidate summary.

If no frame meets the configured quality gates, the pipeline reports `NO_ACCEPTABLE_FRAME` or `NO_PAN_DETECTED` instead of fabricating a result.

## Project structure

```text
Langchain/
├── config.py                 # Runtime configuration and quality thresholds
├── main.py                   # Standalone CLI entry point
├── pyproject.toml            # Installable package configuration
├── requirements.txt          # Legacy/direct dependency list
├── src/
│   ├── vkyc_tool.py          # LangChain/LangGraph tool wrappers
│   ├── pipeline.py           # End-to-end orchestration
│   ├── video_probe.py        # FFprobe metadata inspection
│   ├── video_decoder.py      # Incremental frame decoding
│   ├── frame_sampler.py      # Coarse sampling and refinement windows
│   ├── pan_detector.py       # Prototype PAN/document detector
│   ├── perspective.py        # Corner ordering and perspective warp
│   ├── quality_metrics.py    # Image-quality measurements and gates
│   ├── frame_ranker.py       # Candidate ranking and failure summaries
│   ├── image_enhancement.py  # Viewing-only enhancement
│   ├── ocr_validator.py      # Optional local RapidOCR checks
│   ├── vlm_extractor.py      # Ollama VLM + RapidOCR fallback field extraction
│   ├── db_writer.py          # SQL Server persistence (ksf_loan_onboarding.dbo.Cust_demog)
│   └── report_generator.py   # JSON and CSV report writers
└── tests/                    # Unit and integration tests
```

The `models/` directory is reserved for a future trained detector. The current implementation uses contour and quadrilateral geometry; it does not require a model file.

## Requirements

- Python 3.11 or newer.
- FFmpeg and FFprobe installed and available on the system `PATH`.
- A writable location for generated output files.
- Enough local disk space for extracted images and reports.

On Windows, FFmpeg can be installed with:

```powershell
winget install --id Gyan.FFmpeg.Shared --exact
```

Verify the external dependency before running:

```powershell
ffmpeg -version
ffprobe -version
```

## Installation

From `Langchain/` (using `.venv\Scripts\python.exe` directly also works if PowerShell script execution is disabled):

```powershell
cd Langchain
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

The project is installable through `pyproject.toml`. The package intentionally keeps the existing `config.py` and `src` imports, so the folder structure should not be rearranged after extracting the ZIP.

## Standalone command-line usage

Process one video:

```powershell
vkyc-extract --input input\sample_video.mp4 --output output
```

The equivalent development command is:

```powershell
python main.py --input input\sample_video.mp4 --output output
```

Process every supported video in a directory:

```powershell
vkyc-extract --input input --output output --recursive
```

Useful options:

- `--coarse-fps 10`: override the coarse sampling rate.
- `--refinement-window 0.5`: override the temporal refinement half-window in seconds.
- `--no-enhanced`: do not save the viewing-only enhanced image.
- `--no-csv`: do not save the candidate CSV.
- `--no-ocr`: disable local OCR readability checks.
- `--extract-fields`: opt in to PAN number/name/father's name/date-of-birth extraction.
- `--vlm-base-url URL`: use a different OpenAI-compatible vision endpoint.
- `--vlm-model MODEL`: use a different vision model.
- `--verbose`: enable detailed logging.

## Generated output

For an input such as `input\sample_video.mp4`, the default output is:

```text
output/
└── sample_video/
    ├── best_pan_original.png    # Evidence-preserving extracted frame
    ├── best_pan_enhanced.png    # Optional viewing derivative
    ├── quality_report.json      # Status, metrics, and failure reasons
    ├── candidate_summary.csv    # Candidate-level quality details
    └── extracted_pan_data.json  # Only when field extraction is enabled
```

`best_pan_original.png` is extracted from the original decoded frame and is not denoised or sharpened. The enhanced image is for viewing only and must not replace the original evidence image.

Possible statuses include:

- `SUCCESS`
- `NO_PAN_DETECTED`
- `NO_ACCEPTABLE_FRAME`
- `INVALID_VIDEO`
- `PROCESSING_ERROR`

## Using it as a LangChain or LangGraph tool

The file `src/vkyc_tool.py` provides the LangChain/LangGraph tools:

- `vkyc_extract_pan_frame`: process one video.
- `vkyc_extract_pan_batch`: process a directory of videos.

Install `langgraph` in the host agent project if it is not already installed:

```powershell
pip install langgraph
```

Register the tools with an LLM and LangGraph:

```python
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI

from src.vkyc_tool import get_vkyc_tools

tools = get_vkyc_tools()
llm = ChatOpenAI(model="your-model")
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)
```

Call a tool directly:

```python
result = tools[0].invoke({
    "video_path": "input/sample_video.mp4",
    "output_dir": "output",
    "enable_ocr": True,
})

print(result["status"])
print(result["artifacts"].get("best_pan_original"))
```

The tool returns a JSON-serializable dictionary containing the processing status, selected-frame details, quality metrics, failure reasons, output directory, and paths to generated artifacts.

When called asynchronously with multiple loan IDs, the database workflow processes up to two videos concurrently. For example, four IDs are scheduled in a maximum of two active video-processing jobs at a time. A single loan ID still runs normally. Synchronous `.invoke()` processing remains sequential.

### Folder-based SQL Server workflow

For the complete VKYC-to-database workflow, use `vkyc_extract_and_update_db`. It accepts one common folder and a list of `Partner_Loan_ID` values:

```python
from src.vkyc_tool import VkycExtractAndUpdateDbTool

db_tool = VkycExtractAndUpdateDbTool()
db_result = db_tool.invoke({
    "base_folder_path": r"D:\VKYC\Documents",
    "partner_loan_ids": ["P011", "P012", "P013"],
})
```

The expected folder layout is:

```text
D:\VKYC\Documents\
├── P011\
│   └── one_vkyc_video.mp4
├── P012\
│   └── one_vkyc_video.mp4
└── vkyc_logs\
```

For each loan ID, the tool looks in `base_folder_path\Partner_Loan_ID`, processes the single supported video, and stores extraction artifacts in:

```text
base_folder_path\Partner_Loan_ID\vkyc_output\
```

It updates these columns in `ksf_loan_onboarding.dbo.Cust_demog`:

```text
Vkyc_name   <- extracted name
Vkyc_dob    <- extracted date of birth, formatted as DD-MM-YYYY
Vkyc_pan_no <- extracted PAN number
```

Missing fields are written as SQL `NULL`. If all three fields are missing, the database is not updated. If an update affects zero rows, the result is `PARTNER_LOAN_ID_NOT_FOUND`.

The tool overwrites one log per loan ID under `base_folder_path\vkyc_logs\<Partner_Loan_ID>.log`. Logs contain the loan ID, status, reason, updated fields, and null fields; they do not contain PAN numbers, names, dates of birth, passwords, or connection strings.

Possible workflow statuses include `SUCCESS`, `PARTIAL_SUCCESS`, `FOLDER_NOT_FOUND`, `VIDEO_NOT_FOUND`, `MULTIPLE_VIDEOS_FOUND`, `EXTRACTION_NOT_SUCCESSFUL`, `PARTNER_LOAN_ID_NOT_FOUND`, and `DB_UPDATE_FAILED`.

#### SQL Server connection

Set the complete connection string in the environment variable `MSSQL_CONNECTION_STRING`:

```powershell
$env:MSSQL_CONNECTION_STRING = "DRIVER={ODBC Driver 18 for SQL Server};SERVER=your-server;DATABASE=ksf_loan_onboarding;UID=your-user;PWD=your-password;Encrypt=yes;TrustServerCertificate=yes"
```

The tool first uses the supplied driver. If that driver is unavailable, it detects installed Microsoft SQL Server ODBC drivers and retries with an available driver, preferring the newest one. It does not install or modify drivers. The Python package `pyodbc` is included in the project dependencies, but a Microsoft SQL Server ODBC driver must still be installed on the host machine.

### Integration assumptions

The host LangGraph application must:

1. Run in an environment where this project is installed or importable.
2. Have access to the input video path.
3. Have write permission for the output directory.
4. Share the filesystem with the tool process, or copy the video into the tool worker and upload the generated artifacts afterward.
5. Treat returned artifact paths as local paths; they are not automatically public URLs or file attachments.

For a distributed deployment, mount a shared volume or adapt the wrapper to read from and write to object storage such as S3. Avoid reusing the same output directory concurrently for videos with identical filenames, because output folders are based on the video stem.

## Optional PAN field extraction (Ollama + RapidOCR fallback)

Field extraction is disabled by default for standalone frame extraction (use `--extract-fields` or `extract_fields=True`), and is enabled automatically in `vkyc_extract_and_update_db`. When enabled, the extractor reads the original and enhanced PNGs and writes `extracted_pan_data.json`.

By default, it calls a local **Ollama** vision endpoint (`http://localhost:11434/v1/chat/completions`, model `qwen2.5vl:3b`). If Ollama is not running, unreachable, or fails to extract fields, it automatically falls back to **local RapidOCR** (`local_rapidocr_fallback`).

To use Ollama locally:

```powershell
ollama pull qwen2.5vl:3b
ollama serve
```

You can override the endpoint or model via environment variables or CLI/tool arguments:

```powershell
$env:VLM_BASE_URL = "http://localhost:11434/v1/chat/completions"
$env:VLM_MODEL = "qwen2.5vl:3b"   # or qwen3-vl:4b for slightly stronger blurry-text OCR
```

For a remote OpenAI-compatible endpoint, set `HF_TOKEN` or `VLM_API_KEY` as well.

PAN numbers and personal details are sensitive information. Confirm that sending images to a remote VLM is permitted by the applicable privacy, security, and KYC policies. Automated extraction is assistance only and is not proof of document authenticity.

## Quick Integration & Run Guide (Senior / Production Handoff)

### 1. Environment Variables
```powershell
# Required only for SQL Server DB updates (VkycExtractAndUpdateDbTool)
$env:MSSQL_CONNECTION_STRING = "DRIVER={ODBC Driver 18 for SQL Server};SERVER=<host>;DATABASE=ksf_loan_onboarding;UID=<user>;PWD=<password>;Encrypt=yes;TrustServerCertificate=yes"

# Optional Ollama overrides (defaults shown)
$env:VLM_BASE_URL = "http://localhost:11434/v1/chat/completions"
$env:VLM_MODEL = "qwen2.5vl:3b"
```

### 2. Run via LangChain / LangGraph Tool (`vkyc_extract_and_update_db`)
```python
import asyncio
from src.vkyc_tool import VkycExtractAndUpdateDbTool, get_vkyc_tools

# Bind all 3 tools to an LLM/LangGraph agent:
tools = get_vkyc_tools()

# Or invoke the DB-update tool directly:
result = asyncio.run(
    VkycExtractAndUpdateDbTool().ainvoke({
        "base_folder_path": r"C:\path\to\BasePath",
        "partner_loan_ids": ["P003", "P013"],
    })
)
```

- **Primary VLM:** Calls local Ollama (`qwen2.5vl:3b`) on `http://localhost:11434/v1/chat/completions`.
- **Automatic Fallback:** If Ollama is unavailable, times out, or returns no fields, it automatically falls back to local `RapidOCR` (`local_rapidocr_fallback`).
- **Logs:** Per-loan status logs are written to `<base_folder_path>/vkyc_logs/<Partner_Loan_ID>.log` without logging PII.

## Configuration and calibration

The quality thresholds and ranking weights are in `config.py`, including minimum sharpness and contrast, brightness limits, maximum glare and noise, document confidence and area limits, sampling settings, and quality-score weights.

The defaults are starting values. Calibrate them using representative, authorised VKYC recordings before production use. The contour detector may miss cards with low edge contrast or mistake other rectangular objects for cards. A trained document detector can be added later through the `models/` integration point.

## Testing

For the complete local end-to-end test, follow [TESTING_GUIDE.md](TESTING_GUIDE.md).

```powershell
pytest -v
```

Tests cover the detector, geometry, quality metrics, video probing, pipeline behavior, VLM parsing, and LangChain tool wrappers.

## Privacy and operational notes

- Do not commit VKYC videos, extracted PAN images, reports, API tokens, or `.env` files.
- Restrict access to the output directory because it can contain identity documents and personal data.
- Keep `best_pan_original.png` separate from enhanced derivatives when preserving evidence.
- Add retention, encryption, audit logging, and access controls in the host application.
- Run official PAN/KYC validation separately; this project only selects and evaluates frames.
