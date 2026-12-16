"""Catálogo de presets de modelos GGUF disponíveis no Entendi."""

from __future__ import annotations

from typing import Any

DEFAULT_PRESET_KEY = "qwen3.5-4b-q4_k_m"
DEFAULT_N_CTX = 4096

# Catálogo configurável de modelos Qwen 3.5 em formato GGUF.
# Para adicionar um novo modelo ou quantização (ex: Q5_K_M, Q8_0, outro tamanho):
# basta inserir uma nova chave seguindo exatamente a mesma estrutura abaixo.
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3.5-0.8b-q4_k_m": {
        "name": "Qwen 3.5 0.8B",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-0.8B-GGUF",
        "filename": "Qwen3.5-0.8B-Q4_K_M.gguf",
        "params": "0.8B",
        "ram_estimate": "~1,0 GB",
        "profile": "Ultra leve — ideal para baixa RAM ou testes rápidos",
        "recommended": False,
    },
    "qwen3.5-2b-q4_k_m": {
        "name": "Qwen 3.5 2B",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-2B-GGUF",
        "filename": "Qwen3.5-2B-Q4_K_M.gguf",
        "params": "2B",
        "ram_estimate": "~2,0 GB",
        "profile": "Leve — rápido em CPU com boa qualidade",
        "recommended": False,
    },
    "qwen3.5-4b-q4_k_m": {
        "name": "Qwen 3.5 4B",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-4B-GGUF",
        "filename": "Qwen3.5-4B-Q4_K_M.gguf",
        "params": "4B",
        "ram_estimate": "~3,5 GB",
        "profile": "Padrão equilibrado — recomendado para 8–16 GB RAM",
        "recommended": True,
    },
    "qwen3.5-4b-q8_0": {
        "name": "Qwen 3.5 4B (Alta Precisão)",
        "quantization": "Q8_0",
        "repo_id": "unsloth/Qwen3.5-4B-GGUF",
        "filename": "Qwen3.5-4B-Q8_0.gguf",
        "params": "4B",
        "ram_estimate": "~5,5 GB",
        "profile": "Comparativo 8-bit — maior precisão vs Q4_K_M no mesmo modelo",
        "recommended": False,
    },
    "qwen3.5-9b-q4_k_m": {
        "name": "Qwen 3.5 9B",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        "filename": "Qwen3.5-9B-Q4_K_M.gguf",
        "params": "9B",
        "ram_estimate": "~7,0 GB",
        "profile": "Pesado — maior capacidade, exige mais RAM e CPU",
        "recommended": False,
    },
}
