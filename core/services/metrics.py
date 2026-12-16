"""Dataclasses de métricas e coleta de informações de hardware."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

import psutil


@dataclass
class ModelLoadMetrics:
    """Métricas coletadas durante o carregamento de um modelo GGUF na RAM."""

    preset_key: str
    model_name: str
    quantization: str
    file_path: str
    file_size_mb: float
    ram_before_mb: float
    ram_after_mb: float
    ram_delta_mb: float
    load_time_s: float
    download_time_s: float
    was_downloaded: bool
    n_threads: int
    n_ctx: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceMetrics:
    """Métricas de desempenho coletadas em uma inferência."""

    preset_key: str
    model_name: str
    quantization: str
    n_threads: int
    n_ctx: int
    inference_time_s: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tokens_per_second: float
    process_ram_mb: float
    load_time_s: float
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_process_ram_mb() -> float:
    """Retorna o uso atual de memória RSS do processo Django em megabytes."""
    rss_bytes = psutil.Process(os.getpid()).memory_info().rss
    return round(rss_bytes / (1024 * 1024), 2)


def get_system_hardware_info() -> dict[str, Any]:
    """Retorna resumo do hardware da máquina atual (CPU e RAM)."""
    vm = psutil.virtual_memory()
    return {
        "cpu_physical": psutil.cpu_count(logical=False) or 1,
        "cpu_logical": psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "process_ram_mb": get_process_ram_mb(),
    }
