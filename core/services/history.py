"""Consultas de histórico e comparativo agregado de execuções."""

from __future__ import annotations

from typing import Any

from django.db.models import Avg, Count

from core.models import AnaliseHistorico


def build_history_context() -> dict[str, Any]:
    """Monta o contexto do histórico SQLite e do comparativo agregado."""
    registros = list(AnaliseHistorico.objects.all()[:50])
    comparativo = list(
        AnaliseHistorico.objects.values(
            "modelo_nome",
            "quantizacao",
            "n_threads",
        )
        .annotate(
            total_execucoes=Count("id"),
            media_tokens_s=Avg("tokens_por_segundo"),
            media_ram_mb=Avg("ram_processo_mb"),
            media_load_s=Avg("tempo_carregamento_s"),
            media_inferencia_s=Avg("tempo_inferencia_s"),
        )
        .order_by("modelo_nome", "quantizacao", "n_threads")
    )
    return {
        "historico": registros,
        "comparativo": comparativo,
    }
