"""Catálogo de presets de modelos GGUF disponíveis no Entendi.

Todos os modelos do catálogo usam a mesma quantização (Q4_K_M) para permitir
comparações justas de qualidade, alucinação, RAM e velocidade.
"""

from __future__ import annotations

from typing import Any

DEFAULT_PRESET_KEY = "qwen3.5-2b-q4_k_m"
DEFAULT_N_CTX = 4096
REQUIRED_QUANTIZATION = "Q4_K_M"

# Catálogo enxuto: família Qwen 3.5 + três modelos compactos de alta eficiência.
# Para adicionar um novo modelo: mantenha a mesma estrutura e a quantização Q4_K_M.
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3.5-0.8b-q4_k_m": {
        "name": "Qwen 3.5 0.8B",
        "provider": "Qwen (Alibaba)",
        "license": "Apache 2.0",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-0.8B-GGUF",
        "filename": "Qwen3.5-0.8B-Q4_K_M.gguf",
        "params": "0.8B",
        "file_size_mb": 507.8,
        "ram_estimate": "~1,0 GB",
        "profile": "Ultra leve — ideal para baixa RAM ou testes rápidos",
        "recommended": False,
    },
    "qwen3.5-2b-q4_k_m": {
        "name": "Qwen 3.5 2B",
        "provider": "Qwen (Alibaba)",
        "license": "Apache 2.0",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-2B-GGUF",
        "filename": "Qwen3.5-2B-Q4_K_M.gguf",
        "params": "2B",
        "file_size_mb": 1221.5,
        "ram_estimate": "~2,0 GB",
        "profile": "Leve — rápido em CPU com boa qualidade (recomendado)",
        "recommended": True,
    },
    "qwen3.5-4b-q4_k_m": {
        "name": "Qwen 3.5 4B",
        "provider": "Qwen (Alibaba)",
        "license": "Apache 2.0",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-4B-GGUF",
        "filename": "Qwen3.5-4B-Q4_K_M.gguf",
        "params": "4B",
        "file_size_mb": 2614.0,
        "ram_estimate": "~3,5 GB",
        "profile": "Equilibrado — mais qualidade, porém mais lento em CPU",
        "recommended": False,
    },
    "qwen3.5-9b-q4_k_m": {
        "name": "Qwen 3.5 9B",
        "provider": "Qwen (Alibaba)",
        "license": "Apache 2.0",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        "filename": "Qwen3.5-9B-Q4_K_M.gguf",
        "params": "9B",
        "file_size_mb": 5417.4,
        "ram_estimate": "~7,0 GB",
        "profile": "Mais capacidade — exige mais RAM e CPU",
        "recommended": False,
    },
    "gemma-4-e2b-it-q4_k_m": {
        "name": "Gemma 4 E2B IT",
        "provider": "Google DeepMind",
        "license": "Apache 2.0",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/gemma-4-E2B-it-GGUF",
        "filename": "gemma-4-E2B-it-Q4_K_M.gguf",
        "params": "E2B",
        "file_size_mb": 2962.8,
        "ram_estimate": "~3,9 GB",
        "profile": "Compacto e eficiente — forte concorrente multilíngue",
        "recommended": False,
    },
    "smollm3-3b-q4_k_m": {
        "name": "SmolLM3 3B",
        "provider": "Hugging Face",
        "license": "Apache 2.0",
        "quantization": "Q4_K_M",
        "repo_id": "ggml-org/SmolLM3-3B-GGUF",
        "filename": "SmolLM3-Q4_K_M.gguf",
        "params": "3B",
        "file_size_mb": 1826.6,
        "ram_estimate": "~2,3 GB",
        "profile": "Aberto e multilíngue — excelente seguimento de instruções",
        "recommended": False,
    },
    "phi-4-mini-instruct-q4_k_m": {
        "name": "Phi-4 Mini Instruct",
        "provider": "Microsoft",
        "license": "MIT",
        "quantization": "Q4_K_M",
        "repo_id": "unsloth/Phi-4-mini-instruct-GGUF",
        "filename": "Phi-4-mini-instruct-Q4_K_M.gguf",
        "params": "3.8B",
        "file_size_mb": 2376.4,
        "ram_estimate": "~3,0 GB",
        "profile": "Raciocínio compacto — desafiante em estruturação JSON",
        "recommended": False,
    },
}
