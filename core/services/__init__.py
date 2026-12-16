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
from .history import build_history_context
from .input_extractors import BaseInputExtractor, PlainTextExtractor
from .llm import (
    DEFAULT_PRESET_KEY,
    MODEL_PRESETS,
    InferenceMetrics,
    LLMManager,
    ModelLoadMetrics,
    get_process_ram_mb,
    get_system_hardware_info,
)

__all__ = [
    "ANALYSIS_JSON_SCHEMA",
    "AnalysisError",
    "AnalysisParseError",
    "BaseInputExtractor",
    "DEFAULT_PRESET_KEY",
    "InferenceMetrics",
    "LLMManager",
    "MODEL_PRESETS",
    "ModelLoadMetrics",
    "PlainTextExtractor",
    "analyze_message",
    "build_history_context",
    "check_excerpt_grounding",
    "extract_json_payload",
    "get_process_ram_mb",
    "get_system_hardware_info",
    "validate_and_enrich_analysis",
]
