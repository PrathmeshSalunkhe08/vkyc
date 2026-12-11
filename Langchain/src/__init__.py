"""VKYC PAN Card Best-Frame Extractor package."""

__version__ = "0.1.0"

try:
    from src.vkyc_tool import (
        VkycPanBatchTool,
        VkycPanExtractorTool,
        VkycExtractAndUpdateDbTool,
        get_vkyc_tools,
    )

    __all__ = [
        "__version__",
        "VkycPanExtractorTool",
        "VkycPanBatchTool",
        "get_vkyc_tools",
        "VkycExtractAndUpdateDbTool",
    ]
except ImportError:  # pragma: no cover - optional when langchain-core is not installed
    __all__ = ["__version__"]
