"""Configuração do Django Admin para o histórico de análises."""

from django.contrib import admin

from .models import AnaliseHistorico, BenchmarkExecucao


@admin.register(AnaliseHistorico)
class AnaliseHistoricoAdmin(admin.ModelAdmin):
    list_display = (
        "criado_em",
        "modelo_nome",
        "quantizacao",
        "n_threads",
        "ram_processo_mb",
        "tempo_carregamento_s",
        "tempo_inferencia_s",
        "tokens_gerados",
        "tokens_por_segundo",
    )
    list_filter = ("modelo_nome", "quantizacao", "n_threads")
    search_fields = ("texto_original", "preset_key", "modelo_nome")
    readonly_fields = ("criado_em",)


@admin.register(BenchmarkExecucao)
class BenchmarkExecucaoAdmin(admin.ModelAdmin):
    list_display = ("criado_em", "total_casos", "repeticoes")
    readonly_fields = (
        "criado_em",
        "modelos_avaliados",
        "total_casos",
        "repeticoes",
        "resultado_json",
        "ranking_json",
    )
