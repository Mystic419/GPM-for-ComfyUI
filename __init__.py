from .gpm_dependency_status import print_startup_diagnostics

try:
    print_startup_diagnostics()
except Exception as exc:
    print(f"[GPM startup] Dependency diagnostics failed: {exc}")

from .gpm_gallery_browser_node import GPMGalleryBrowser
from .gpm_prompt_combiner_node import GPMPromptCombiner
from .gpm_moss_layout import GPMMOSSLayoutCompiler
from .gpm_moss_gallery_node import GPMMOSSGalleryBrowser
from .gpm_moss_scanner_node import GPMMOSSImageAnalyzer, GPMMOSSFolderScanner
from .gpm_vlm_internal_diagnostics_node import GPMVLMInternalDiagnostics
from .gpm_vlm_prompt_loader_node import GPMVLMPromptLoaderNode
from .gpm_vlm_prompt_saver_node import GPMVLMPromptSaverNode
from . import gpm_vlm_prompt_routes as _gpm_vlm_prompt_routes  # noqa: F401
from .gpm_vlm_scanner_internal_node import GPMVLMScannerInternal, GPMVLMScannerInternalAdvanced

NODE_CLASS_MAPPINGS = {
    "GPM Gallery Browser": GPMGalleryBrowser,
    "GPM Prompt Combiner": GPMPromptCombiner,
    "GPM MOSS Layout Compiler": GPMMOSSLayoutCompiler,
    "GPM MOSS Gallery Browser": GPMMOSSGalleryBrowser,
    "GPM MOSS Image Analyzer": GPMMOSSImageAnalyzer,
    "GPM MOSS Folder Scanner": GPMMOSSFolderScanner,
    "GPM VLM Scanner (Internal)": GPMVLMScannerInternal,
    "GPM VLM Scanner (Internal Advanced)": GPMVLMScannerInternalAdvanced,
    "GPM VLM Internal Diagnostics": GPMVLMInternalDiagnostics,
    "GPM VLM Prompt Loader": GPMVLMPromptLoaderNode,
    "GPM VLM Prompt Saver": GPMVLMPromptSaverNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GPM Gallery Browser": "GPM Gallery Browser",
    "GPM Prompt Combiner": "GPM Prompt Combiner",
    "GPM MOSS Layout Compiler": "GPM MOSS Layout Compiler",
    "GPM MOSS Gallery Browser": "GPM MOSS Gallery Browser",
    "GPM MOSS Image Analyzer": "GPM MOSS Image Analyzer",
    "GPM MOSS Folder Scanner": "GPM MOSS Folder Scanner",
    "GPM VLM Scanner (Internal)": "GPM VLM Scanner (Internal)",
    "GPM VLM Scanner (Internal Advanced)": "GPM VLM Scanner (Internal Advanced)",
    "GPM VLM Internal Diagnostics": "GPM VLM Internal Diagnostics",
    "GPM VLM Prompt Loader": "GPM VLM Prompt Loader",
    "GPM VLM Prompt Saver": "GPM VLM Prompt Saver",
}

WEB_DIRECTORY = "./web"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
