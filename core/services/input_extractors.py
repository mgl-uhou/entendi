"""Extratores de texto modulares para o pipeline de análise.

Na v1 o projeto aceita apenas texto colado pelo usuário (PlainTextExtractor).
Esta abstração mantém a camada de entrada desacoplada de `analyzer.py` e
`llm.py`, permitindo plugar futuros extratores de OCR para imagens ou PDFs
(ex: `IndraOCRExtractor` ou `TesseractOCRExtractor`) sem alterar o restante
do pipeline de simplificação.

Exemplo de extensão futura (v2):
    class TesseractOCRExtractor(BaseInputExtractor):
        def extract_text(self, payload: bytes | Path) -> str:
            # Converte imagem/PDF em texto e valida se não está vazio.
            ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseInputExtractor(ABC):
    """Interface base para extratores de texto de diferentes origens."""

    @abstractmethod
    def extract_text(self, payload: Any) -> str:
        """Extrai e normaliza o texto bruto a partir da entrada fornecida."""


class PlainTextExtractor(BaseInputExtractor):
    """Extrator padrão para mensagens em texto puro coladas na interface."""

    def extract_text(self, payload: Any) -> str:
        if not isinstance(payload, str):
            raise ValueError("A mensagem deve ser fornecida como texto.")

        normalized = payload.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            raise ValueError("A mensagem não pode estar vazia.")

        return normalized
