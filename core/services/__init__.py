"""Camada de serviços do projeto Entendi."""

from .analyzer import (
    ANALYSIS_JSON_SCHEMA,
    AnalysisError,
    AnalysisParseError,
    analyze_message,
    check_excerpt_grounding,
    extract_json_payload,
    validate_and_enrich_analysis,
)
from .benchmark import (
    BENCHMARK_CASES,
    FAST_BENCHMARK_CASE_IDS,
    evaluate_benchmark_case,
    run_benchmark,
    select_benchmark_cases,
    serialize_cases,
)
from .history import build_history_context
from .input_extractors import BaseInputExtractor, PlainTextExtractor
from .llm import (
    DEFAULT_PRESET_KEY,
    MODEL_PRESETS,
    REQUIRED_QUANTIZATION,
    InferenceMetrics,
    LLMManager,
    ModelDownloadRequiredError,
    ModelLoadMetrics,
    get_process_ram_mb,
    get_system_hardware_info,
)
from .local_discovery import (
    get_scan_roots,
    import_local_model,
    scan_local_gguf_models,
)

__all__ = [
    "ANALYSIS_JSON_SCHEMA",
    "BENCHMARK_CASES",
    "AnalysisError",
    "AnalysisParseError",
    "BaseInputExtractor",
    "DEFAULT_PRESET_KEY",
    "FAST_BENCHMARK_CASE_IDS",
    "InferenceMetrics",
    "LLMManager",
    "MODEL_PRESETS",
    "ModelDownloadRequiredError",
    "ModelLoadMetrics",
    "PlainTextExtractor",
    "REQUIRED_QUANTIZATION",
    "analyze_message",
    "build_history_context",
    "check_excerpt_grounding",
    "evaluate_benchmark_case",
    "extract_json_payload",
    "get_process_ram_mb",
    "get_scan_roots",
    "get_system_hardware_info",
    "import_local_model",
    "run_benchmark",
    "scan_local_gguf_models",
    "select_benchmark_cases",
    "serialize_cases",
    "validate_and_enrich_analysis",
]
