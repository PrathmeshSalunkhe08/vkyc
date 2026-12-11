# VKYC PAN Card Extractor & DB Updater

Extracts the clearest PAN card frame from recorded VKYC videos, reads PAN fields (`ID Number`, `Name`, `Father's Name`, `Date of Birth`), and updates SQL Server (`ksf_loan_onboarding.dbo.Cust_demog`).

- **Primary VLM:** Local **Ollama** (`qwen2.5vl:3b`) via `http://localhost:11434/v1/chat/completions`
- **Automatic Fallback:** Local **RapidOCR** (`local_rapidocr_fallback`) if Ollama is unavailable, times out, or returns no fields

## Project Structure

```text
Langchain/
├── config.py                 # Thresholds, weights, and Ollama/VLM defaults
├── main.py                   # Standalone CLI entry point
├── pyproject.toml            # Package & dependency configuration
├── requirements.txt          # Direct dependency list
└── src/
    ├── vkyc_tool.py          # LangChain/LangGraph tools (get_vkyc_tools)
    ├── pipeline.py           # End-to-end orchestration & JSON/CSV reports
    ├── video_io.py           # Video probe, frame decoder, and sampling
    ├── frame_quality.py      # PAN detection, perspective warp, quality & ranking
    ├── pan_extractor.py      # Ollama VLM + RapidOCR readability & fallback
    └── db_writer.py          # SQL Server update helper (pyodbc)
```

## Step 1: Install Dependencies

1. **System Dependencies:**
   - **Python 3.11+**
   - **Ollama** (optional; falls back to RapidOCR if not running):
     ```powershell
     winget install Ollama.Ollama
     ollama pull qwen2.5vl:3b
     ```
   - **FFmpeg / FFprobe** (recommended; falls back to OpenCV if missing):
     ```powershell
     winget install --id Gyan.FFmpeg.Shared --exact
     ```
   - **Microsoft ODBC Driver 18 for SQL Server** (required only for `vkyc_extract_and_update_db`)

2. **Python Virtual Environment & Packages:**
   ```powershell
   cd Langchain
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```

## Step 2: Setup

1. **Configure `.env` (or Environment Variables):**
   Copy `.env.example` to `.env` inside `Langchain/` and set your SQL Server credentials (automatically loaded at startup):
   ```powershell
   Copy-Item .env.example .env
   ```
   Or set directly in PowerShell:
   ```powershell
   # Required for SQL Server DB update
   $env:MSSQL_CONNECTION_STRING = "DRIVER={ODBC Driver 18 for SQL Server};SERVER=<host>;DATABASE=ksf_loan_onboarding;UID=<user>;PWD=<password>;Encrypt=yes;TrustServerCertificate=yes"

   # Optional Ollama overrides (defaults shown)
   $env:VLM_BASE_URL = "http://localhost:11434/v1/chat/completions"
   $env:VLM_MODEL = "qwen2.5vl:3b"
   ```

2. **Prepare Input Folder Structure:**
   ```text
   BasePath/
   ├── P003/<video>.webm
   └── P013/<video>.webm
   ```
   Each `<Partner_Loan_ID>` folder must contain one supported video. Output folders (`vkyc_output/` and `vkyc_logs/`) are created automatically.

## Step 3: Run & Test

1. **Quick Import & Compile Check:**
   ```powershell
   .\.venv\Scripts\python.exe -m compileall -q config.py main.py src
   .\.venv\Scripts\python.exe -c "from src.vkyc_tool import get_vkyc_tools; print([t.name for t in get_vkyc_tools()])"
   ```

2. **Test Frame + Field Extraction via CLI (No DB):**
   ```powershell
   .\.venv\Scripts\python.exe main.py --input ..\BasePath\P003 --output ..\BasePath\P003\vkyc_output --extract-fields
   ```

3. **Run Full Extraction + SQL Server DB Update (via `main.py`):**
   ```powershell
   .\.venv\Scripts\python.exe main.py --base-path ..\BasePath --loan-ids P003 P013
   ```

## Integration (LangChain / LangGraph)

```python
import asyncio
from src.vkyc_tool import VkycExtractAndUpdateDbTool, get_vkyc_tools

# Bind all 3 tools (vkyc_extract_pan_frame, vkyc_extract_pan_batch, vkyc_extract_and_update_db)
tools = get_vkyc_tools()

# Or invoke extraction + DB update directly
result = asyncio.run(
    VkycExtractAndUpdateDbTool().ainvoke({
        "base_folder_path": r"C:\path\to\BasePath",
        "partner_loan_ids": ["P003", "P013"],
    })
)
```

## Generated Outputs

- `best_pan_original.png` — rectified unmodified PAN image
- `best_pan_enhanced.png` — viewing-enhanced derivative
- `extracted_pan_data.json` — extracted PAN fields + `extraction_backend` (`ollama_vlm` or `local_rapidocr_fallback`)
- `quality_report.json` — selection status and quality metrics
- `candidate_summary.csv` — per-candidate quality scores
- `vkyc_logs/<Partner_Loan_ID>.log` — per-loan status log (no PII logged)
